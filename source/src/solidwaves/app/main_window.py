"""SolidWaves main window: menus, ribbon, four panes around the 3D view, status bar."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSize, QStandardPaths, Qt
from PySide6.QtGui import QAction, QKeySequence, QUndoStack
from PySide6.QtWidgets import (QApplication, QDialog, QFileDialog, QInputDialog, QLabel, QMainWindow, QMessageBox,
                               QHBoxLayout, QSplitter, QStackedWidget, QTabBar, QToolBar, QToolButton, QVBoxLayout, QWidget)

from . import errors
from .. import version_text
from ..engine.definition import PORT_ENDS, Definition, Element, build, port_end
from ..engine.tier1 import Tier1Settings, geometry_key
from ..engine.driver import load_library_entries, save_user_entry
from ..project import PROJECT_KIND, PROJECT_SUFFIX, GeometryDocument, Project, is_project_file
from . import gl, theme
from .commands import AddElement, EditElement, FlipFront, RemoveElement, RemoveElements, RenameRegion
from .dialogs import BoundaryDialog, DriverDialog, EarDialog, FloorDialog, PortDialog, WallDialog
from .panes import ElementTree, WorkflowPane, pane
from .results import ResultsPane
from .viewer import VIEW_ORDER, VIEW_TEXT, ModelView
from .window_analysis import MARKERS, AnalysisMixin, _duration, _marker, compare_peaks  # noqa: F401
from .window_facets import FacetsMixin
from .window_healing import HealingMixin
from .window_paths import PathsMixin
from .window_tier2 import Tier2Mixin

RIBBON_TABS = ("Elements", "Mesh", "Analysis", "Results", "Crossover", "Tools")   # input first (R1); no Model tab
                                                                                 # (VM5: its tools moved)
LATER = {  # ribbon commands planned for later phases (shown disabled, with the phase in the tooltip)
    "Elements": [("vector-square", "Boundary", 2), ("speaker", "Driver", 2), ("speaker-off", "Passive radiator", 3),
                 ("pipe", "Port", 3), ("view-grid-outline", "Brace", 3), ("|", "", 0),   # doc 3 D1
                 ("home-floor-0", "Environment", 2), ("ear-hearing", "Ear", 2)],
    "Mesh": [("tune", "Frequency targets", 4), ("grid", "Mesh", 4), ("grid-large", "Check mesh", 4)],
    "Analysis": [("check-decagram-outline", "Check", 2), ("vector-polyline", "Check paths", 3), ("|", "", 0),
                 ("numeric-0-box-outline", "Tier 0", 3), ("numeric-1-box-outline", "Tier 1", 3),
                 ("numeric-2-box-outline", "Tier 2", 4), ("tune", "Simulation settings", 3), ("|", "", 0),
                 ("stop-circle-outline", "Stop", 4)],
    "Results": [("export-variant", "Export", 3), ("|", "", 0), ("camera-outline", "Image", 3), ("|", "", 0),
                ("layers-triple-outline", "Section plot", 3)],   # doc 3 R4; the
                # plots are the pane's tabs, not repeated here (audit A7)
    "Crossover": [("sitemap-outline", "Signal chain", 3), ("|", "", 0),
                  ("call-split", "2-way", 3), ("source-branch", "3-way", 3), ("|", "", 0),
                  ("tune", "DSP settings", 3), ("power", "Bypass DSP", 3), ("export-variant", "Export DSP", 3),
                  ("|", "", 0),
                  ("resistor", "Passive network", 6)],
    "Tools": [("speaker-multiple", "Driver library", 2), ("file-chart-outline", "Validation report", 5)],
}
LATER_NOTE = {}




_DIFF_KEYS = (("Sd", "Sd", 1e4, "cm²", 1), ("Fs", "Fs", 1.0, "Hz", 1), ("Qts", "Qts", 1.0, "", 2),
              ("Qes", "Qes", 1.0, "", 2), ("Qms", "Qms", 1.0, "", 2), ("Vas", "Vas", 1e3, "L", 1),
              ("Re", "Re", 1.0, "Ω", 2), ("Le", "Le", 1e3, "mH", 2), ("Bl", "Bl", 1.0, "T·m", 2),
              ("Mms", "Mms", 1e3, "g", 1), ("Xmax", "Xmax", 1e3, "mm", 1), ("Sp", "Sp", 1e4, "cm²", 1),
              ("Mmp", "Mmp", 1e3, "g", 1))


def model_check_lines(warnings, infos, names=()) -> list[str]:
    """The model check's Log lines (B-242). The gaps between panels and the sliver air spaces are the Model quality
    row's (block K, window_facets.quality_refresh): one Log line for the model, not one per gap or sliver. The near-flush
    joints on the outside merged into one line, without places. The Workflow tab's Model check row gives the places, each
    once (engine.quality.check_tip, B-326). A warning on an element or surface of `names` ("Port 1: ...") reads "Warning for Port 1: ...", as the
    setup checks do: "Check: Port 1: ..." was a chain of colons (B-301)."""
    import re

    from ..engine.quality import gap_widths, span
    out_gap = re.compile(r"faces ([\d.]+) mm apart at \([^)]*\) mm, on the outside of the cabinet\.")
    sliver = re.compile(r"(?:[^:]+: sliver region of [\d.]+ cm³|\d+ tiny sealed gaps? below [\d.]+ L, .*)$")
    named = tuple(f"{n}: " for n in names)
    lines = [("Warning for " if named and w.startswith(named) else "Check: ") + w.rstrip(".") + "." for w in warnings
             if not gap_widths([w]) and not sliver.match(w)]   # each a full sentence (the screw-hole advice had none)
    notes, outside = [], []
    for t in infos:
        m = out_gap.match(t)
        if m:
            outside.append((float(m.group(1)), t))
        else:
            notes.append("Note: " + t.rstrip(".") + ".")
    if len(outside) == 1:
        lines.append("Note: " + outside[0][1].rstrip(".") + ".")
    elif outside:
        lines.append(f"Note: {len(outside)} nearly flush joints of {span([d for d, _ in outside])} on the outside of "
                     "the cabinet. They do not affect the enclosed air.")
    return lines + notes


def _library_diff(old: dict, new: dict) -> str:
    """The values that changed between an element's copy and the library entry: "Sd 130.7 → 124.7 cm² · Fs 40.0 →
    31.0 Hz" (B-113), or "" when only other fields differ. A change too small to show at the decimals shown is left
    out."""
    out = []
    for k, label, sc, unit, dec in _DIFF_KEYS:
        a, b = old.get(k), new.get(k)
        try:
            a, b = float(a), float(b)
        except (TypeError, ValueError):
            continue
        sa, sb = f"{a * sc:.{dec}f}", f"{b * sc:.{dec}f}"
        if abs(a - b) > 1e-3 * max(abs(a), abs(b), 1e-12) and sa != sb:
            out.append(f"{label} {sa} → {sb}" + (f" {unit}" if unit else ""))
    more = len(out) - 4
    return " · ".join(out[:4] + ([f"{more} more"] if more > 0 else []))


GONE_TIER1 = ("quality", "symmetry", "workers")   # Tier 1 settings no longer set in the app (28.11): one line mesh, mirror
#                                                 lines always reused, the processes automatic. "quality" is no setting
#                                                 at all since 30.11: an old project's key is read and ignored


class MainWindow(AnalysisMixin, Tier2Mixin, PathsMixin, HealingMixin, FacetsMixin, QMainWindow):
    def __init__(self):
        super().__init__()
        self.project: Project | None = None
        self.doc: GeometryDocument | None = None
        self.definition = Definition()
        self._build_pending = None                       # an assembly's document whose build waits for healing
        self.build = None
        self._cache: dict[str, object] = {}
        self.undo = QUndoStack(self)
        self.undo.cleanChanged.connect(lambda clean: None)
        self.dirty = False
        self._gl_text = ""
        self.tier1_model = self.tier1_key = self.tier1_job = None
        self.extraction_cache = {}                       # Tier 1 line extractions, kept in the project file
        self.tier1_settings = Tier1Settings()            # one line mesh (B-206): the program's, sized per job
        self.project_air = None                          # the project's own air {T, alt, rh}, None: the program's
        self.paths_method, self.paths_details, self.paths_compare_on, self.paths_other = "mesh", False, False, None
        self.paths_run = None                            # a run's paths in the Paths panel, not yet shown (B-016)
        self.paths_view_mode = "wireframe"               # the display mode of the paths view: the user's last choice
        self.paths_mirror_halves = False                 # (session only); mirror halves drawn (Paths > Advanced)
        self.tier1_store = {}                            # A3, B-222: geometry key -> (model, run settings), the last
        #                                                  few assembled, so Tier 1 and Tier 2 switch without a build
        self.resize(1600, 1000)
        self._build()
        self._update_title()

    # ---- layout ----------------------------------------------------------------------------
    def _build(self):
        self.actions = {}
        self._menus()
        central = QWidget()
        v = QVBoxLayout(central)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(self._ribbon())
        body = QWidget()
        b = QVBoxLayout(body)
        b.setContentsMargins(6, 6, 6, 6)
        self.view = ModelView()
        self.tree = ElementTree()
        self.work = WorkflowPane()
        self.results = ResultsPane()
        top, bottom, vs = QSplitter(Qt.Horizontal), QSplitter(Qt.Horizontal), QSplitter(Qt.Vertical)
        for s in (top, bottom, vs):
            s.setHandleWidth(6)
        self.side_stack = QStackedWidget()               # the tree, or the open tool in its place (SolidWorks'
        self.side_stack.addWidget(self.tree)             # PropertyManager; audit A1: tools never cover the window)
        self.tool_host = self._tool_host()
        self.side_stack.addWidget(self.tool_host)
        self.center_stack = QStackedWidget()             # the 3D view, or the signal chain (Crossover > Signal chain)
        self.center_stack.addWidget(self.view)
        self.center_stack.currentChanged.connect(self._heal_release_later)   # back to the model: a held dialog
        self.signal_editor = None
        self.panes = {"3D Model": pane("3D Model", self.center_stack, "cube-outline"),
                      "Acoustic Elements": pane("Acoustic Elements", self.side_stack, "file-tree-outline"),
                      "Analysis": pane("Analysis", self.work, "tune-variant"),
                      "Results": pane("Results", self.results, "chart-bell-curve")}
        top.addWidget(self.panes["3D Model"])
        top.addWidget(self.panes["Acoustic Elements"])
        bottom.addWidget(self.panes["Analysis"])
        bottom.addWidget(self.panes["Results"])
        self.rows = {"3D Model": top, "Acoustic Elements": top, "Analysis": bottom, "Results": bottom}
        self.maximised = None
        for name, pn in self.panes.items():
            pn.head.doubleClicked.connect(lambda name=name: self.toggle_pane(name))
        self.panes["Results"].head.layout().addWidget(self.results.head_row, 3)   # status and Run in the title bar
        top.setSizes([960, 600])
        bottom.setSizes([640, 920])
        vs.addWidget(top)
        vs.addWidget(bottom)
        vs.setSizes([580, 370])
        self.vsplit = vs
        b.addWidget(vs)
        v.addWidget(body, 1)
        self.setCentralWidget(central)
        self.st_main, self.st_sel, self.st_units, self.st_model = QLabel("Ready"), QLabel(""), QLabel("mm"), QLabel("")
        self.st_xyz = QLabel("")
        self.st_xyz.setMinimumWidth(190)
        self.st_xyz.setToolTip("Model coordinates under the cursor, in mm")
        sb = self.statusBar()
        sb.addWidget(self.st_main, 1)
        self._busy_box()
        for w in (self.st_xyz, self.st_sel, self.st_units, self.st_model):
            sb.addPermanentWidget(w)
        self.view.cursorMoved.connect(
            lambda p: self.st_xyz.setText("" if p is None else "x {:.1f}  y {:.1f}  z {:.1f}".format(*p)))
        self.view.facePicked.connect(self.select_face)
        self.view.upChosen.connect(self.set_up_axis)
        self.view.set_view_actions({nm: self.actions["view_" + nm] for nm in VIEW_ORDER})   # the keys in its drop-down
        self.view.set_button_actions({k: self.actions[a] for k, a in (   # its bar's tips: 'Name (key): ...'
            ("fit", "fit"), ("iso", "view_iso"), ("normal", "normal"), ("persp", "persp"), ("section", "section"),
            ("shaded_edges", "shaded_edges"), ("shaded", "shaded"), ("wireframe", "wireframe"))})
        self.results.tabsArranged.connect(self._tabs_arranged)
        self.results.smoothingChanged.connect(self._smoothing_changed)
        self.results.line_colour = self.space_colour     # the Line tab's line in its space's colour of the moment
        self.results.line_fem = self._line_fem           # the Line tab of a Tier 2 line: the FEM field
        self.results.fem_line = self._fem_line           # a line space with no Tier 1 line (B-337)
        self.results.line_fem_range = lambda ln: self._tier2_space_ranges(self.tier1_model).get(ln) \
            if getattr(self, "tier1_model", None) is not None else None
        from . import colour_menu                        # right-click a swatch or a key entry: its colour in place
        self.tree.colour_menu = lambda m, name: colour_menu.add_space_entry(m, self, name)
        self.results.set_colour_menu(lambda m, key, tab: colour_menu.add_entry(m, self, key, plot=tab))
        from .field_view import FieldView
        self.field = FieldView(self)                     # pressure / velocity along the paths (block D)
        self.view.fieldRequested.connect(self.field.set_mode)
        self.results.frequencyPicked.connect(self.field.picked)
        self.results.probe_source = self.field.slice.probe_curves   # the section plot's probes (Results > Probe)
        self.results.probe_quantity = lambda: self.field.slice.what  # ... in the plot's quantity (B-362)
        from .analysis_tab import AnalysisController
        self.analyses = AnalysisController(self)         # the Analysis tab: saved analyses, the one shown
        theme.on_change(self._theme_changed)
        self.load_user_settings()
        from .dialog_base import ToolEnter               # Enter confirms the docked tool or the section (B-224: also
        self._tool_enter = ToolEnter(self)               # before any tool was opened)
        QApplication.instance().installEventFilter(self._tool_enter)
        self.view.hoverInfo.connect(lambda t: t and self.st_main.setText(t))
        self.view.stateChanged.connect(self._view_changed)
        self.view.stale_hook = self.paths_stale          # path lines of an earlier definition drawn faded (9.12)
        self.tree.faceSelected.connect(self.select_face)
        self.tree.editRequested.connect(self.edit_element)
        self.tree.environmentRequested.connect(self.edit_environment)
        self.tree.deleteRequested.connect(lambda n: self.undo.push(RemoveElement(self, n)))
        self.tree.deleteManyRequested.connect(lambda ns: self.undo.push(RemoveElements(self, ns)))
        self.tree.flipRequested.connect(lambda ns: self.undo.push(FlipFront(self, ns)))
        self.tree.elementsSelected.connect(self.elements_selected)
        self.tree.renameRegionRequested.connect(self.rename_region)
        self.tree.regionModelRequested.connect(self.set_region_model)
        self.tree.allModelsRequested.connect(self.set_all_tier2)
        self.tree.pruneModelsRequested.connect(self.prune_unmatched)
        self.tree.placeStuffingRequested.connect(self.place_unused_stuffing)
        self.tree.regionLossesRequested.connect(self.edit_region_losses)
        self.tree.splitRequested.connect(lambda _r: self.check_paths())
        self.tree.isolateRequested.connect(self.isolate_region)
        self.view.hiddenChanged.connect(lambda: setattr(self.tree, "isolated",
                                                        self.view.isolated[0] if self.view.isolated else None))
        self.tree.capSelected.connect(self.element_selected)
        self.tree.regionSelected.connect(self.region_selected)
        self.tree.regionsSelected.connect(self.regions_selected)
        self.view.escapePressed.connect(self.escape)
        self.view.deletePressed.connect(self.delete_in_view)
        self.view.pathsToggled.connect(self.show_paths)
        self.view.modeChosen.connect(self._mode_chosen)
        self.work.currentChanged.connect(self._work_tab)
        self.tree.braceRequested.connect(self.brace_from_detected)
        self.tree.healingSelected.connect(self.healing_row_selected)
        self.tree.healingRequested.connect(lambda: self.open_healing())
        self.tree.healAssemblyRequested.connect(lambda: self.heal_assembly())
        self.tree.facetsRequested.connect(lambda: self.simplify_facets())
        self.tree.bracesRequested.connect(self.braces_from_detected)
        self.results.exportRequested.connect(self.export_result)
        self.results.logMessage.connect(lambda t: self.work.message(t))
        self.results.runRequested.connect(lambda: self.run_tier1(whole=self._t2_shown_whole()))   # the shown run again
        self.results.spaceRequested.connect(self.set_space)

    def _act(self, key, text, slot, shortcut=None, icon=None):
        a = QAction(text, self)
        if icon:
            theme.set_icon(a, icon)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        a.triggered.connect(slot)
        self.actions[key] = a
        self.addAction(a)                                # shortcuts work without a menu bar (ribbon only)
        return a

    def _undo_key(self, redo: bool):
        """Undo / Redo of a definition step (Ctrl+Z, Ctrl+Y). While a tool is open, the keys belong to the tool: a
        text field undoes its typing (Qt takes the key first), elsewhere nothing changes in the tree."""
        if self.side_stack.currentWidget() is self.tool_host and self.tool_host.scroll.widget() is not None:
            self.st_main.setText("Close the tool to undo or redo a step.")
            return
        (self.undo.redo if redo else self.undo.undo)()

    def _menus(self):
        """The commands (actions, with their shortcuts). The menu bar is not shown: File and Help are drop-downs
        at the ends of the ribbon's tab row, every other command is on a ribbon tab or in the 3D view's bar."""
        mb = self.menuBar()
        mb.setVisible(False)
        f = mb.addMenu("&File")
        self.file_menu = f
        f.addAction(self._act("import", "New project from STEP...", self._ask_import, "Ctrl+N", "import"))
        self.actions["import"].setShortcuts([QKeySequence("Ctrl+N"), QKeySequence("Ctrl+I")])   # audit D3
        f.addAction(self._act("open", "Open project...", self._ask_open, "Ctrl+O", "folder-open-outline"))
        self.recent_menu = f.addMenu("Open recent")
        self.recent_menu.setToolTipsVisible(True)        # each project's full path
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        f.addAction(self._act("save", "Save project", self._save, "Ctrl+S", "content-save-outline"))
        f.addAction(self._act("saveas", "Save project as...", self._ask_save_as, "Ctrl+Shift+S", "content-save-all-outline"))
        f.addSeparator()
        f.addAction(self._act("replace_geometry", "Replace geometry...", self._ask_replace, "Ctrl+R", "file-replace-outline"))
        self.actions["replace_geometry"].setEnabled(False)
        f.setToolTipsVisible(True)
        f.addSeparator()
        f.addAction(self._act("settings", "Settings...", self.settings_dialog, None, "cog-outline"))
        f.addSeparator()
        f.addAction(self._act("quit", "Exit", self.close, "Ctrl+Q"))
        e = mb.addMenu("&Edit")
        # B-125: on the window, as every other command (the menu bar is hidden: its actions' keys never fired)
        ua = self._act("undo", "Undo", lambda: self._undo_key(False), "Ctrl+Z", "undo")
        ra = self._act("redo", "Redo", lambda: self._undo_key(True), "Ctrl+Y", "redo")
        for a, can in ((ua, self.undo.canUndoChanged), (ra, self.undo.canRedoChanged)):
            a.setEnabled(False)
            can.connect(a.setEnabled)
        e.addAction(ua)
        e.addAction(ra)
        e.addSeparator()
        e.addAction(self._act("clearsel", "Clear selection", self.escape, "Esc"))   # then the section tool, Isolate
        vm = mb.addMenu("&View")
        for m, txt, key in (("shaded_edges", "Shaded with edges", "1"), ("shaded", "Shaded", "2"), ("wireframe", "Wireframe", "3")):
            vm.addAction(self._act(m, txt, lambda _=False, m=m: self.view.choose_mode(m), key))
        vm.addSeparator()
        vm.addAction(self._act("section", "Section", lambda: self.view.section_off() if self.view.section["enabled"]
                              else self.view.open_section_tool(), "S", "box-cutter"))
        vm.addSeparator()
        for i, nm in enumerate(VIEW_ORDER):              # SolidWorks' keys: Ctrl+1 Front ... Ctrl+7 Isometric
            vm.addAction(self._act("view_" + nm, VIEW_TEXT[nm], lambda _=False, nm=nm: self.view.set_view(nm),
                                   f"Ctrl+{i + 1}"))
        vm.addAction(self._act("fit", "Fit all", lambda: self.signal_editor.fit() if self.signal_editor is not None
                               and self.center_stack.currentWidget() is self.signal_editor else self.view.fit(),
                               "F", "fit-to-screen"))
        vm.addAction(self._act("normal", "Normal to", lambda: self.view.normal_to(), "Ctrl+8", "arrow-collapse-down"))
        vm.addAction(self._act("persp", "Perspective", lambda: self.view.set_perspective(
            not self.view.buttons["persp"].isChecked()), None, "perspective-more"))
        vm.addSeparator()
        vm.addAction(self._act("shot", "Save image...", self._ask_screenshot, None, "camera-outline"))
        ins = mb.addMenu("&Insert")
        ins.addAction(self._act("check", "Model check", self.run_check, None, "check-decagram-outline"))
        ins.addAction(self._act("boundary", "Boundary...", self.add_boundary, "B", "vector-square"))
        ins.addAction(self._act("driver", "Driver...", self.add_driver, "D", "speaker"))
        ins.addAction(self._act("port", "Port...", self.add_port, "P", "pipe"))
        ins.addAction(self._act("brace", "Brace...", self.add_brace, None, "view-grid-outline"))
        ins.addAction(self._act("passive_radiator", "Passive radiator...", lambda: self.add_passive_radiator(), None,
                                "speaker-off"))
        # an action's tooltip is the line after 'Name (shortcut): ' on its ribbon button (theme.command_tip)
        self.actions["passive_radiator"].setToolTip("on a cut-out, tuned by its added mass")
        self.actions["brace"].setToolTip("a panel inside an air space. Keep it, or Ignore it for a quicker run")
        ins.addAction(self._act("environment", "Environment...", lambda: self.edit_environment(), None, "home-floor-0"))
        self.actions["environment"].setToolTip("free air, floor, wall or corner, and the model's up axis")
        ins.addAction(self._act("ear", "Ear...", self.add_ear, None, "ear-hearing"))
        ins.addAction(self._act("check_paths", "Check paths", lambda: self.check_paths(), "Ctrl+P", "vector-polyline"))
        self.actions["check_paths"].setToolTip("air spaces as Tier 1 models them, centrelines, fork cuts, routes")
        ins.addSeparator()
        ins.addAction(self._act("library", "Driver library...", lambda: self.open_library(), None, "speaker-multiple"))
        self.actions["library"].setToolTip("browse, edit and import drivers and passive radiators")
        ins.addAction(self._act("import_drivers", "Import driver files to my library...", self.import_drivers, None,
                                "speaker-multiple"))
        an = mb.addMenu("&Analysis")
        an.addAction(self._act("tier0", "Tier 0 indicators", self.show_tier0, None, "numeric-0-box-outline"))
        an.addAction(self._act("tier1", "Run Tier 1", self.run_tier1, "F5", "numeric-1-box-outline"))
        an.addAction(self._act("tier2", "Run Tier 2", self.run_tier2, None, "numeric-2-box-outline"))
        self.actions["tier2"].setEnabled(False)          # (enabled once a space is set to Tier 2: _tier2_tree_state)
        an.addAction(self._act("stop", "Stop the running analysis", lambda *_: self.stop_analysis(resume=True), None, "stop-circle-outline"))
        self.actions["stop"].setEnabled(False)
        an.addSeparator()
        an.addAction(self._act("tier1_settings", "Simulation settings...", self.tier1_settings_dialog, None, "tune"))
        an.addAction(self._act("export_results", "Export results...", self.export_results, None, "export-variant"))
        a = self._act("section_plot", "Section plot", lambda on: self.field.set_mode("section" if on else None), None,
                      "layers-triple-outline")
        a.setCheckable(True)
        a.setToolTip("Tier 2 field on the section plane, with probes and cavity modes")
        an.addAction(a)
        xo = mb.addMenu("Crossover")
        a = self._act("signal_chain", "Signal chain", lambda on: self.show_signal_chain(on), None, "sitemap-outline")
        a.setCheckable(True)
        a.setToolTip("DSP chain editor in place of the 3D view. Drag blocks onto the wires")
        xo.addAction(a)
        xo.addAction(self._act("xo_2way", "2-way crossover...", lambda: self.crossover_preset(2), None, "call-split"))
        xo.addAction(self._act("xo_3way", "3-way crossover...", lambda: self.crossover_preset(3), None, "source-branch"))
        xo.addAction(self._act("dsp_settings", "DSP settings...", self.dsp_settings, None, "tune"))
        a = self._act("dsp_bypass", "Bypass DSP", lambda on: self.dsp_bypass(on), None, "power")
        a.setCheckable(True)
        a.setToolTip("all drivers at input level. The chain is kept")
        xo.addAction(a)
        xo.addAction(self._act("dsp_export", "Export DSP...", self.dsp_export, None, "export-variant"))
        for k, tip in (("xo_2way", "linked low and high drivers, the frequency and slope"),
                       ("xo_3way", "linked low, mid and high drivers, two frequencies"),
                       ("dsp_settings", "digital biquads at 44.1, 48 or 96 kHz, or the analog prototype"),
                       ("dsp_export", "biquads per output at the sample rate, for miniDSP or Equalizer APO")):
            self.actions[k].setToolTip(tip)
        self.actions["export_results"].setToolTip("FRD, ZMA, CSV tables and plot images of the current result")
        for name in ("Mesh", "Results"):
            m = mb.addMenu(name)
            a = m.addAction("Arrives in a later phase")
            a.setEnabled(False)
        h = mb.addMenu("&Help")
        h.addAction(self._act("about", "About SolidWaves", self._about))
        self.help_menu = h

    @staticmethod
    def _style_ribbon_tabs(tabs):
        tabs.setStyleSheet(f"QTabBar::tab{{background:transparent;border:none;padding:5px 14px;color:{theme.TXT2};}}"
                           f"QTabBar::tab:selected{{color:{theme.BRIGHT};border-bottom:2px solid {theme.ACC};}}")

    def _theme_changed(self):
        """A new palette (Settings > Appearance > Theme): what is not drawn from the style sheet is drawn again."""
        from shiboken6 import isValid
        if not isValid(self) or not self.isVisible():    # a closed window
            return
        self._style_ribbon_tabs(self.ribbon_tabs)
        if getattr(self, "results", None) is not None:
            self.results.retheme()
        if getattr(self, "build", None) is not None:
            try:
                self._refresh()
            except Exception:                            # noqa: BLE001 - a redraw only
                pass
        ed = getattr(self, "signal_editor", None)
        if ed is not None:
            ed.scene.update()
            for n in getattr(ed, "nodes", {}).values():
                n.update()
        if getattr(self, "view", None) is not None:
            self.view.render()

    def _ribbon(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(6, 2, 6, 0)
        v.setSpacing(0)
        tabs = QTabBar()
        tabs.setExpanding(False)
        tabs.setDrawBase(False)
        self._style_ribbon_tabs(tabs)
        stack = QStackedWidget()
        self.ribbon_tabs, self.ribbon_stack = tabs, stack
        for name in RIBBON_TABS:
            tabs.addTab(name)
            bar = QToolBar()
            bar.setIconSize(QSize(22, 22))
            if name == "Elements":                       # Undo / Redo where the definition is made; Import / Open /
                for label, icon, slot, sig in (("Undo", "undo", self.undo.undo, self.undo.canUndoChanged),
                                               ("Redo", "redo", self.undo.redo, self.undo.canRedoChanged)):
                    b = QToolButton()                     # fixed label; the action text names the step
                    theme.set_icon(b, icon)
                    b.setText(label)
                    b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
                    b.setMinimumWidth(56)
                    b.setEnabled(False)
                    b.clicked.connect(slot)
                    sig.connect(b.setEnabled)
                    tip = theme.bind_command_tip(b, self.actions[label.lower()], "", label)   # 'Undo (Ctrl+Z): step'
                    (self.undo.undoTextChanged if label == "Undo" else self.undo.redoTextChanged).connect(tip.set_desc)
                    bar.addWidget(b)                      # Save: the File drop-down
                bar.addSeparator()
            now = {"Check": "check", "Check paths": "check_paths", "Boundary": "boundary", "Driver": "driver", "Port": "port", "Tier 0": "tier0", "Tier 1": "tier1", "Tier 2": "tier2", "Stop": "stop", "Environment": "environment", "Passive radiator": "passive_radiator",
                   "Ear": "ear", "Brace": "brace", "Simulation settings": "tier1_settings", "Image": "shot", "Export": "export_results",
                   "Signal chain": "signal_chain", "2-way": "xo_2way", "3-way": "xo_3way", "DSP settings": "dsp_settings", "Bypass DSP": "dsp_bypass",
                   "Export DSP": "dsp_export",
                   "Driver library": "library", "Section plot": "section_plot"}
            for icon, label, phase in LATER.get(name, []):
                if icon == "|":
                    bar.addSeparator()
                    continue
                if label in now:
                    self._ribbon_button(bar, self.actions[now[label]], label)
                    continue
                if phase > 3:                            # later phases: not shown until they arrive (audit A7)
                    continue
                b = QToolButton()
                theme.set_icon(b, icon)
                b.setText(label)
                b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
                b.setMinimumWidth(62)
                b.setEnabled(False)
                b.setToolTip(LATER_NOTE.get(label, f"{label}: arrives in Phase {phase}"))
                bar.addWidget(b)
            stack.addWidget(bar)
        tabs.currentChanged.connect(stack.setCurrentIndex)
        for i, name in enumerate(RIBBON_TABS):           # a tab with nothing to use yet: hidden (audit A7); Crossover
            if name in ("Mesh",):
                tabs.setTabVisible(i, False)
        tabs.currentChanged.connect(lambda i: RIBBON_TABS[i] == "Crossover" and self.ensure_signal())
        tabs.currentChanged.connect(lambda i: RIBBON_TABS[i] == "Elements" and self.show_3d())
        row = QHBoxLayout()
        row.setSpacing(4)
        for text, menu in (("File", self.file_menu), ("?", self.help_menu)):
            b = QToolButton()
            b.setText(text)
            b.setMenu(menu)
            b.setPopupMode(QToolButton.InstantPopup)
            b.setAutoRaise(True)
            b.setObjectName("ribbonFile" if text == "File" else "ribbonHelp")
            if text == "File":
                row.addWidget(b)
                row.addWidget(tabs)
                row.addStretch(1)
            else:
                b.setToolTip("Help")
                row.addWidget(b)
        v.addLayout(row)
        v.addWidget(stack)
        line = QWidget()
        line.setFixedHeight(1)
        line.setStyleSheet(f"background:{theme.EDGE};")
        v.addWidget(line)
        return w

    def _tool_host(self):
        """The panel a tool opens in: its title with OK / Cancel on top (SolidWorks), the tool below in one column
        that scrolls vertically only."""
        from PySide6.QtWidgets import QFrame, QScrollArea
        host = QWidget()
        v = QVBoxLayout(host)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        head = QWidget()
        head.setObjectName("toolHead")
        h = QHBoxLayout(head)
        h.setContentsMargins(6, 4, 4, 4)
        host.title = QLabel("")
        host.title.setObjectName("toolTitle")
        h.addWidget(host.title, 1)
        host.head, host.head_layout = head, h
        v.addWidget(head)
        sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.NoFrame)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        host.scroll = sc
        v.addWidget(sc, 1)
        host.buttons = None
        return host

    def dock_tool(self, dlg):
        """Show a tool in the Acoustic Elements pane in place of the tree; the tree returns when it closes."""
        from PySide6.QtWidgets import QDialogButtonBox
        h = self.tool_host
        self._undock(h.scroll.widget())
        dlg.setWindowFlags(Qt.Widget)
        dlg.setMinimumWidth(0)
        bb = dlg.findChild(QDialogButtonBox)
        if bb is not None:                               # OK / Cancel at the top of the panel
            bb.setParent(h.head)
            h.head_layout.addWidget(bb)
            bb.show()
        h.buttons = bb
        if getattr(self, "_tool_enter", None) is None:  # Enter / Return confirms the docked tool (R17)
            from .dialog_base import ToolEnter
            self._tool_enter = ToolEnter(self)
            QApplication.instance().installEventFilter(self._tool_enter)
        h.title.setText(dlg.windowTitle())
        dlg.windowTitleChanged.connect(h.title.setText)
        h.scroll.setWidget(dlg)
        self.side_stack.setCurrentWidget(h)
        dlg.finished.connect(lambda _=0, dlg=dlg: self._undock(dlg))
        dlg.show()
        return dlg

    def _close_tool(self):
        """The tool open in the side pane cancelled (a new model or project: it was for the one before)."""
        dlg = self.tool_host.scroll.widget()             # docked = open, the pane shown or not
        try:
            if dlg is not None:
                dlg.reject()
        except RuntimeError:                             # deleted with its close
            pass
        self.element_dialog = None

    def _undock(self, dlg):
        h = self.tool_host
        if dlg is None or h.scroll.widget() is not dlg:
            return
        h.scroll.takeWidget()
        if h.buttons is not None:
            h.head_layout.removeWidget(h.buttons)
            h.buttons.setParent(dlg)                     # deleted with the tool
            h.buttons.hide()
            h.buttons = None
        dlg.setParent(None)
        h.title.setText("")
        self.side_stack.setCurrentWidget(self.tree)
        self._heal_release_later()                       # a Healing dialog held for this tool opens now

    def _ribbon_button(self, bar, action, label):
        b = QToolButton()
        if label in ("Driver", "Passive radiator"):     # right-click: the library for this kind
            kind = "driver" if label == "Driver" else "passive_radiator"
            b.setContextMenuPolicy(Qt.CustomContextMenu)
            b.customContextMenuRequested.connect(lambda pos, b=b, kind=kind: self._ribbon_menu(b, pos, kind))
        action.setIconText(label)                        # the button's text follows the action's icon text: the
        b.setDefaultAction(action)                       # short label stays when the action changes (VM5: "Stop")
        b.setText(label)
        theme.bind_command_tip(b, action)                # 'Run Tier 1 (F5)', 'Check paths (Ctrl+P): ...'
        b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        b.setMinimumWidth(56)
        bar.addWidget(b)

    # ---- model and project -----------------------------------------------------------------
    def import_step(self, path) -> GeometryDocument:
        """Load a STEP file into a new (unsaved) project. An assembly (several bodies) is then checked in the
        background; open joints between its bodies open the Healing dialog (window_healing)."""
        t0 = time.time()
        self._build_pending = None                       # the model before is not built on its dialog's close
        self.trial_cancel()
        self._heal_close_dialog()
        self._close_tool()                               # a tool for the model before: its OK would add to this one
        self.show_3d()                                   # the new model in view, not the signal chain (VM 12.11 U4)
        doc = self._load_geometry(path, f"Importing {Path(path).name}")
        self.project = None
        self.undo.clear()
        self.definition = Definition()
        self.tier1_settings = Tier1Settings()            # a new project: the default analysis settings
        self.paths_method, self.paths_other = "mesh", None
        self.project_air = None                          # a new project: the program's air
        self._cache = {}
        self.extraction_cache = {}
        self._tier2_reset()
        self._logged_checks, self._logged_model_checks = set(), set()
        self.work.log.clear()                            # a new model: the previous one's messages go
        self._settings_notes_again()
        self.view.set_section(enabled=False)             # and its section plane (rim clicks would hit the cut)
        self.stop_analysis()
        self.tier1_model = self.tier1_key = self.tier1_result = self.run_settings = None
        self.tier1_store, self._restored_geometry, self._library_updated = {}, None, {}
        self.apply_air()                                 # (after the model before is gone)
        self.paths, self.paths_run, self._paths_mode_before = None, None, None
        self.work.reset_paths()
        self._reset_results()
        self.healing = None
        self.facets = None
        self.tree.facets_offer = False
        self._facets_cancel()
        self._build_pending = None
        self._set_doc(doc)
        self.source_step = Path(path)                    # the CAD export (Replace geometry, Watch the STEP file)
        self.geometry_options_changed()
        if getattr(doc, "parts", 1) > 1:                 # an assembly: built once healing is decided (P15: the build
            self._build_pending = doc                    # of the unhealed bodies was 87 % of the import, thrown away)
            self.work.set_stage(1, None, "waiting for the assembly check")
        else:
            self.rebuild()
        self.dirty = True
        dt = time.time() - t0
        self.work.message(f"Imported {Path(path).name}: {len(doc.solids)} solid{'s' if len(doc.solids) != 1 else ''}, {doc.n_faces} faces, "
                          f"{len(doc.display['triangles'])} display triangles, {dt:.1f} s")
        self._update_title()
        self.status_ready()
        self._new_session_state()
        self._heal_after_import(path)
        self._facets_after_import(path)                  # faceted panels: the Faceted surfaces dialog (B-209)
        return doc

    LOAD_ASYNC_BYTES = 2_000_000     # a STEP file this large or larger is read in a worker process, the busy bar
                                     # moving meanwhile; a smaller one reads faster than a worker starts

    def _load_geometry(self, path, text):
        """The STEP read with the status bar's busy bar and its text shown first (no silent wait), a failure in the
        Log before it is raised. A large file is read in a worker process while the window paints (the bar moves;
        clicks wait until it is in)."""
        try:
            with self.busy_wait(text):
                try:
                    large = Path(path).stat().st_size >= self.LOAD_ASYNC_BYTES
                except OSError:
                    large = False
                return self._load_in_worker(path) if large else GeometryDocument.load(path)
        except Exception as ex:
            self.work.message(f"{text} failed. {type(ex).__name__}: {ex}")
            raise
        finally:
            self.st_main.setText("Ready")

    def _load_in_worker(self, path):
        from PySide6.QtCore import QEventLoop

        from .jobs import load_job
        job = load_job(path, parent=self)
        out, loop = {}, QEventLoop()
        job.finished.connect(lambda doc: (out.setdefault("doc", doc), loop.quit()))
        job.failed.connect(lambda t: (out.setdefault("error", t), loop.quit()))
        QApplication.restoreOverrideCursor()             # the bar shows the wait; the cursor stays usable
        try:
            job.start()
            if not job.done:
                loop.exec(QEventLoop.ExcludeUserInputEvents)
        finally:
            QApplication.setOverrideCursor(Qt.WaitCursor)   # busy_wait restores it
            job.cancel()
        if "doc" not in out:
            raise RuntimeError(out.get("error", "the STEP read stopped"))
        return out["doc"]

    def _new_session_state(self):
        """A new model or project: the library's filters start afresh (they are kept while one project is open). The
        Driver and Passive radiator tools start empty again, "Please select driver", as at the app's start (B-160)."""
        self.library_filters = None
        for k in ("last_driver", "last_driver_pick", "last_pr", "last_pr_pick"):
            self.__dict__.pop(k, None)

    def status_ready(self):
        """The status bar back to rest: no hover text of a closed tool, no coordinates of another model (audit C8);
        a Healing dialog held for the open tool keeps its line."""
        from .window_healing import HELD_TEXT
        self.st_main.setText(HELD_TEXT if self._heal_pending is not None else "Ready")
        self.st_xyz.setText("")

    def toggle_pane(self, name: str):
        """Fill the window below the ribbon with one pane, or go back to the layout as it was."""
        if self.maximised is None:
            self._layout_sizes = [sp.sizes() for sp in (self.vsplit, *dict.fromkeys(self.rows.values()))]
            for other, pn in self.panes.items():
                pn.setVisible(other == name)
            for sp in dict.fromkeys(self.rows.values()):
                sp.setVisible(sp is self.rows[name])
            self.maximised = name
        else:
            for pn in self.panes.values():
                pn.setVisible(True)
            for sp in dict.fromkeys(self.rows.values()):
                sp.setVisible(True)
            for sp, sz in zip((self.vsplit, *dict.fromkeys(self.rows.values())), self._layout_sizes):
                sp.setSizes(sz)
            self.maximised = None

    def _reset_results(self):
        """A new model or project: no results, Tier 0 / Tier 1 stages back to waiting."""
        self.results.clear()
        self.work.set_stage(6, None, "waiting")
        self.work.set_stage(7, None, "waiting")
        self._tier1_steps_reset()
        t2 = self.T2_STAGE
        for i in (t2, t2 + 1, t2 + 2):                   # the Tier 2 rows: listed, waiting until a run uses the
            self.work.set_stage(i, None, "waiting")      # FEM (B-279)

    def confirm_discard(self, doing: str) -> bool:
        """Before replacing the current project: offer to save unsaved changes. False = the user cancelled."""
        if self.doc is None or not self.dirty or getattr(self, "_no_prompt", False):
            return True
        name = self.project.name if self.project else Path(self.doc.path).stem
        r = QMessageBox.question(self, "Unsaved changes", f"Save the changes to {name} before {doing}?",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
        if r == QMessageBox.Cancel:
            return False
        if r == QMessageBox.Save:
            self._save()
            return not self.dirty                    # the save dialog was cancelled: stay
        return True

    def _set_doc(self, doc):
        """A model in: import, Open project, Replace geometry and its undo / redo all pass here."""
        fv = getattr(self, "field", None)
        if fv is not None:                               # the 3D field of the model before closes, its timer stops
            fv.reset()
        self.doc = doc
        self._logged_model_checks = set()               # its model check is logged once (B-242)
        self.build = None
        self._apply_up(reorient=False)
        self.view.set_document(doc)
        self.tree.healing = self.healing
        self.quality = self.tree.quality = None          # the Model quality row: once the model is built
        self.tree.populate(doc, self.project.name if self.project else None)
        n_s = len(doc.solids)
        self.work.set_stage(0, True, f"{n_s} solid{'s' if n_s != 1 else ''}, {doc.n_faces} faces, mm"
                            + (", 2.5D extrusion" if doc.extrusion["ok"] else ""))
        s = doc.size * 1e3
        self.st_model.setText(f"{s[0]:.0f} × {s[1]:.0f} × {s[2]:.0f} mm · {doc.n_faces} faces")
        self.select_face(-1)
        if "replace_geometry" in self.actions:
            self.actions["replace_geometry"].setEnabled(bool((getattr(self, "user_settings", {}) or {})
                                                             .get("replace_geometry")))

    def save_project(self, path=None) -> Project:
        """Save; a new project needs a file name (the STEP file is copied into the project)."""
        if self.doc is None:
            raise RuntimeError("nothing to save")
        self.analyses.wait_saved()                       # a save still writing in the background ends first
        if self.project is None:
            if path is None:
                raise ValueError("a new project needs a file name")
            self.project = Project.create(path, self.doc.path, pack=False)
            self.doc.path = self.project.geometry_path
        elif path is not None:
            self.project.save(path, pack=False)          # packed once, below (a second replace at once: WinError 32)
            self.doc.path = self.project.geometry_path
        self.project.view = self.view.state()
        self.project.selection = [self.doc.faces[t].fingerprint() for t in self.view.selected if t in self.doc.faces]
        self.project.definition = self.definition.to_dict()
        self.project.settings = dict(tier1={k: v for k, v in self.tier1_settings.__dict__.items() if k not in GONE_TIER1},
                                     paths=dict(method=self.paths_method))
        if getattr(self, "project_air", None):         # the project's own air (Simulation settings > Air)
            self.project.settings["air"] = dict(self.project_air)
        if getattr(self, "source_step", None) is not None:
            self.project.settings["source_step"] = str(self.source_step)
        heal = self._healing_to_project()
        if heal:                                         # the healing applied, and the assembly it came from
            self.project.settings["healing"] = heal
        fac = self._facets_to_project()
        if fac:                                          # faceted surfaces simplified, and the STEP as imported
            self.project.settings["facets"] = fac
        if self.extraction_cache:
            self.project.save_extractions(self.extraction_cache)
        self.analyses.to_project(self.project)           # the analyses' FEM fields (B-099)
        self._tier2_to_project(self.project)             # Tier 2 settings and FEM results (window_tier2)
        try:                                             # the shown result, the kept ones, the probes (B-099)
            stored = self.results.stored()
        except Exception as ex:                          # noqa: BLE001 - the project itself is still saved
            stored = None
            self.work.message(f"Results not saved with the project. {type(ex).__name__}: {ex}")
        self.project.save_results(stored)
        self.project.save(pack=False)
        self.analyses.pack(self.project)                 # the project file: above 100 MB in the background
        self.dirty = False
        self.undo.setClean()
        self._remember_recent()
        self._refresh()
        if self.view.selected:
            self.tree.show_face(self.view.selected[0])
        self.work.message(f"Saved project to {self.project.location}")
        self._update_title()
        return self.project

    def open_project(self, path) -> Project:
        self.analyses.wait_saved()
        p = Project.open(path)
        self._build_pending = None
        self._library_updated = {}                       # the last open's library update (B-113): not this project's
        self._heal_close_dialog()
        self._close_tool()
        doc = self._load_geometry(p.geometry_path, f"Opening {Path(path).name}")
        self.project = p
        self.undo.clear()
        self.definition = Definition.from_dict(p.definition)
        known = Tier1Settings().__dict__                 # the project's own analysis settings (defaults if none)
        saved = {k: v for k, v in (p.settings or {}).get("tier1", {}).items() if k in known
                 and k not in GONE_TIER1}                # (removed 28.11: read without error, dropped)
        self.tier1_settings = Tier1Settings(**{**Tier1Settings().__dict__, **saved})
        self.paths_method, self.paths_other = "mesh", None   # no method choice (the Voxel fallback removed 28.11)
        air = (p.settings or {}).get("air")              # the project's own air; none (older projects): the program's
        self.project_air = {k: float(air[k]) for k in ("T", "alt", "rh")} if isinstance(air, dict) else None
        self._cache = {}
        self.extraction_cache = p.load_extractions()
        self._logged_checks, self._logged_model_checks = set(), set()
        self.work.log.clear()
        self._settings_notes_again()
        self._tier2_from_project(p)                      # Tier 2 settings and FEM results (window_tier2)
        self.view.set_section(enabled=False)
        self.stop_analysis()
        self.tier1_model = self.tier1_key = self.tier1_result = self.run_settings = None
        self.tier1_store = {}
        self.apply_air()                                 # the project's air before its results are shown again
        self.paths, self.paths_run, self._paths_mode_before = None, None, None
        self.work.reset_paths()
        self._reset_results()
        self.healing = self._healing_from_project(p)
        self._facets_cancel()
        self.facets = self._facets_from_project(p)
        self.tree.facets_offer = False
        self._set_doc(doc)
        src = (p.settings or {}).get("source_step")
        self.source_step = Path(src) if src else None
        self.geometry_options_changed()
        self.rebuild()
        sec = dict((p.view or {}).get("section") or {})
        if sec:                                          # a project opens in 3D: the section's place kept, the cut
            sec["enabled"] = False                       # off (B-101, the user 16.11)
        self.view.restore(dict(p.view or {}, **({"section": sec} if sec else {})))
        self.view.fit()                                 # the saved direction, the whole model in the view (audit C13:
                                                         # a camera saved in another window size opened close in)
        tags = [doc.resolve(fp) for fp in p.selection]
        missing = sum(t is None for t in tags)
        tags = [t for t in tags if t is not None]
        if tags:
            self.select_face(tags[0])
        self.dirty = False
        from .panes import count
        self.work.message(f"Opened project {p.name}" + (f". {count(missing, 'saved face')} not found in the geometry."
                                                         if missing else ""))
        self._migrate_spaces()
        self._migrate_split_entries()
        self._migrate_stale_settings()
        self._migrate_stuffing()
        self._facets_after_open()                        # faceted panels not simplified: a Log line (B-209)
        self._sync_library_on_open()
        self._results_from_project(p)
        self._update_title()
        self.status_ready()
        self._new_session_state()
        self._remember_recent()
        return p

    def _results_from_project(self, p):
        """B-099: the results saved with the project shown again without a run: the current result, the kept ones
        with their names, the drive and the probes. Out of date only when the definition or the geometry differs
        from the one they were solved with (_restored_follow). The 3D field is not saved."""
        self._restored_geometry = None
        st = p.load_results()
        if st is None:
            return
        if not self.results.restore(*st, design=str(self.doc.path)):
            self.work.message("Saved results not read. Run to show them again.")
            return
        r = self.results.result
        rd = self.results.meta.get("definition")
        self.tier1_result = r                            # the run before the next one: kept for Compare
        self._result_definition = rd.copy() if rd is not None else self.definition.copy()
        self._restored_geometry = str(self.doc.path)
        if self._workflow_restore(self.results.meta):    # B-235: the run's rows as they were
            self._stage7, self._stage7_tip = self.work.stages.item(7, 1).text(), self.work.stages.item(7, 1).toolTip()
        else:                                            # saved before B-235: no rows of its steps
            self.work.set_stage(7, True, f"{len(r.f)} frequencies, opened with the project")
            self._tier1_steps_reset("Run to show")
        from .panes import count
        n = len(self.results.kept)
        self.work.message("Saved results shown" + (f" with {count(n, 'analysis', 'analyses')}" if n else "") + ".")
        added = list(getattr(self.results, "migrated", None) or [])
        if added:                                        # saved by an earlier build: its unsaved runs are rows now
            nums = added[0] if len(added) == 1 else ", ".join(added[:-1]) + " and " + added[-1]
            self.work.message(f"The run not saved in this project is now analysis {nums}. Every run now adds an "
                              "analysis, saved with the project." if len(added) == 1 else
                              f"The runs not saved in this project are now analyses {nums}. Every run now adds an "
                              "analysis, saved with the project.")
        self._restored_follow()
        self.follow_chain()                              # saved with another chain: weighted again (B-219)
        self.analyses.from_project(p)                    # their FEM fields, the 3D field without a run (B-099)
        self.analyses.refresh()                          # the up-to-date ticks against the opened model

    def _restored_follow(self):
        """Results opened with the project, no Tier 1 run since: out of date once the definition or the geometry
        differs from theirs. A run replaces them (window_analysis._tier1_follow then takes over)."""
        if getattr(self, "tier1_model", None) is not None or self.results.result is None \
                or getattr(self, "_restored_geometry", None) is None:
            return
        rd = getattr(self, "_result_definition", None)
        from ..engine.medium import AIR
        air = self.results.meta.get("air")                # (c, rho) of the run: the project's or the program's air
        air_off = air is not None and (abs(float(air[0]) - AIR.c) > 1e-9 or abs(float(air[1]) - AIR.rho) > 1e-12)
        from .window_analysis import _without_signal     # (the chain: follow_chain, B-219)
        if self._restored_geometry != str(self.doc.path) or rd is None \
                or _without_signal(rd) != _without_signal(self.definition) or air_off:
            if not self.results.meta.get("stale"):
                upd = getattr(self, "_library_updated", None) or {}
                why = ("Updated from the library since these results. Run to update them.\n" + "\n".join(
                    f"{el}: {d}" if d else el for el, d in upd.items())) if upd else \
                    "The definition or the geometry changed since these results were saved. Run to update them." \
                    if not air_off else "The air changed since these results. Run to update them."
                self.results.set_stale("Out of date: Run to update", why)
            self.results.meta["stale_edit"] = True       # (an Undo back to their definition: current again)
            self._workflow_stale((self.results.meta.get("stale_text") or ("", ""))[1])
        elif self.results.meta.get("stale_edit"):        # B-162 with saved results: the edit undone, they fit again
            res = self.results
            res.set_result(res.result, {k: v for k, v in res.meta.items()
                                        if k not in ("stale", "stale_settings", "stale_edit", "stale_text")},
                           keep_view=True)
            self._workflow_current()
        elif self.results.meta.get("stale"):             # saved out of date: the rows say so too
            self._workflow_stale((self.results.meta.get("stale_text") or ("", ""))[1])

    def _migrate_spaces(self):
        """Projects before 2026-10-25 stored a radiation space per mouth / port end / driver front. The window
        now takes it from the environment (Floor, Wall): stored values are dropped, with a note."""
        d = self.definition.copy()
        dropped = []
        for e in d.elements:
            for k in ("space", "space_a", "space_b", "space_rear"):
                v = e.params.pop(k, None)
                if v and float(v) < 4.0:
                    dropped.append(f"{e.name} {float(v):g}π")
        if not dropped:
            return
        self.definition = d
        self.rebuild()
        self.dirty = True
        txt = ("The radiation space now comes from the Environment. No floor is full space, a Floor half space, Floor "
               "and Wall quarter space. Stored values dropped: " + ", ".join(dropped) + ".")
        if not d.planes():
            txt += " Set the Environment where the cabinet stands. The project does not hold its position."
        self.work.message(txt)
        self._inform("Radiation space", txt)

    def _migrate_split_entries(self):
        """B-119: models, stuffing and names stored before a crossing boundary was split into one surface per pair of
        spaces find their space again (engine.definition.rekey_split_entries); one Log line names them."""
        from ..engine.definition import rekey_split_entries
        if self.build is None:
            return
        moved = rekey_split_entries(self.definition, self.build)
        if moved:
            self.dirty = True
            self.rebuild()
            self.work.message(f"Settings of {', '.join(moved)} kept after the boundaries were split into one surface "
                              "per pair of spaces.")

    def _migrate_stale_settings(self):
        """B-259 on opening: settings stored for spaces that no longer exist (their surfaces bound no space, their
        point finds none). Model settings are dropped with one Log line naming them. Stuffing is asked once
        (_ask_stuffing): moved, dropped, or kept as an unused setting until answered."""
        from ..engine.definition import stale_settings
        if self.build is None:
            return
        d = self.definition.copy()
        try:
            res = stale_settings(d, self.build)
        except Exception as ex:                          # noqa: BLE001 - the settings left as they are, said
            self.work.message(f"Settings of the air spaces not checked. {type(ex).__name__}: {ex}")
            return
        for t in res.lines:
            self.work.message(t)
        for q in res.asks:
            self._ask_stuffing(d, q)
        if d.region_models != self.definition.region_models:
            self.definition = d
            self.dirty = True
            self.rebuild()

    def _migrate_stuffing(self):
        """Stuffing saved with older defaults (the limp frame before 2026-11-16, polyester 20 µm and later 35 µm with
        Garai's law) takes today's on reading: fixed frame, polyester 20 µm with Bies & Hansen's law
        (Definition.from_dict, engine.losses.migrate_stuffing). A Log line on open names them. Other stored values
        stay."""
        named = {tuple(sorted(r["caps"])): r["name"] for r in (getattr(self.build, "regions", None) or [])}
        named.update({tuple(sorted(r["caps"])): r["name"] for r in self.definition.region_names})
        by_change = {}                                   # one sentence per change, its spaces named together
        for caps, ch in getattr(self.definition, "stuffing_migrated", []):
            by_change.setdefault(", ".join(ch), []).append(named.get(tuple(sorted(caps)), " / ".join(caps)))
        from ..engine.definition import names_text, natural_key
        done = [f" {names_text(sorted(ns, key=natural_key))}: {ch}." for ch, ns in by_change.items()]
        if not done:
            return
        self.dirty = True
        self.work.message("Stuffing set to the defaults of 2026-12-01." + "".join(done)
                          + " Set them back in the space's stuffing for earlier results.")

    def _bind_settings(self):
        """Block Q (B-255): the stored models and stuffing held to their spaces by the point stored with each
        (engine.definition.bind_settings). A setting moved to its space by its point gets one Log line."""
        from ..engine.definition import bind_settings, names_text
        try:
            moved = bind_settings(self.definition, self.build)
        except Exception as ex:                          # noqa: BLE001 - the settings by their surfaces alone, said
            self.work.message(f"Settings of the air spaces not checked. {type(ex).__name__}: {ex}")
            return
        if moved:
            self.dirty = True
            self.work.message(f"Settings kept on {names_text(moved)}. The surfaces bounding "
                              f"{'it' if len(moved) == 1 else 'them'} changed.")

    # ---- definition ------------------------------------------------------------------------------
    def _build_definition(self, definition: Definition):
        """Build (or fetch from the cache) the given definition on the current geometry."""
        key = definition.build_json()
        r = self._cache.get(key)
        if r is None:
            t0 = time.time()
            with self.busy_wait("Building model"):
                r = build(self.doc.path, definition)
            self._last_build_s = time.time() - t0        # how long this model builds: a tool's next trial build
            self._cache_put(key, r)                      # waits for it or runs in a worker
        return r

    @property
    def build(self):
        """The current model's build. An assembly's build held back at import (healing undecided) is made on first
        use: a tool, a check, a run, a script."""
        if self._build_res is None and self.__dict__.get("_build_pending") is not None:
            self.ensure_build()
        return self._build_res

    @build.setter
    def build(self, value):
        self._build_res = value

    def ensure_build(self):
        """The build held back at an assembly's import (healing undecided), made now: a tool, a check or a run
        needs it, or healing was declined."""
        if self.doc is not None and getattr(self, "_build_pending", None) is self.doc:
            with self.busy_wait("Building model"):
                self.rebuild()

    def _ensure_build_later(self):
        """ensure_build once the current event is done (a dialog closing: a new model may follow at once)."""
        from PySide6.QtCore import QTimer
        if getattr(self, "_build_pending", None) is not None:
            QTimer.singleShot(0, self.ensure_build)

    def rebuild(self):
        if self.doc is None:
            return
        self._build_pending = None
        self.build = self._build_definition(self.definition)
        self._bind_settings()
        self._apply_up()
        self._refresh()
        b = self.build
        enclosed = [r for r in b.check["regions"] if not r["exterior"] and not r["sliver"]]
        txt = f"{len(b.openings)} opening{'s' if len(b.openings) != 1 else ''}"
        if enclosed:
            txt += f", {len(enclosed)} sealed space{'s' if len(enclosed) != 1 else ''}"
        txt += f", {b.check['enclosed'] * 1e3:.2f} L enclosed" if b.check["enclosed"] > 1e-5 else ""
        from ..engine.quality import check_tip          # B-326: one sentence per space's joints, each place once
        tip, nw = check_tip(b.check["warnings"], b.check.get("infos") or [])   # infos: joints on the outside (B-071)
        if nw:
            txt += f", {nw} warning{'s' if nw != 1 else ''}"
        self.work.set_stage(1, not b.check["warnings"], txt, "\n".join(tip))
        d = self.definition
        if d.elements:
            levels = [b.status(e.name)[0] for e in d.elements]
            from .panes import count
            npr = len(d.of_kind("passive_radiator"))
            txt = ", ".join([count(len(d.of_kind("boundary")), "boundary", "boundaries"),
                             count(len(d.of_kind("driver")), "driver")]
                            + ([count(npr, "passive radiator")] if npr else [])
                            + ([count(len(d.of_kind("port")), "port")] if d.of_kind("port") else [])
                            + ([count(len(d.of_kind("ear")), "ear")] if d.of_kind("ear") else []))   # audit C14
            for lev, word in (("error", "errors"), ("warning", "warnings"), ("incomplete", "incomplete")):
                if lev in levels:
                    txt += f", {levels.count(lev)} {word}"
            if not d.of_kind("driver"):
                txt += ", incomplete: no driver"
            from ..engine.definition import lead
            detail = "\n".join(lead(e.name, b.status(e.name)[1]) for e in d.elements
                                if b.status(e.name)[0] in ("error", "warning", "incomplete"))
            self.work.set_stage(2, not any(x in ("error", "warning") for x in levels) and bool(d.of_kind("driver")), txt,
                                detail)
        else:                                            # the user's rule (2.12): an Undo to no element says so
            from ..engine.assistant import NO_DRIVER
            self.work.set_stage(2, None, "No driver defined", NO_DRIVER)
        # check messages: logged when they appear, not again on every refresh while they stay. The model check's
        # own lines once per model (B-242: a rebuild renames the air spaces, and the same gaps came again)
        lead = {"info": "Note on", "warning": "Warning for", "error": "Error in"}
        geo = model_check_lines(b.warnings, b.check.get("infos") or [],
                                [e.name for e in self.definition.elements] + list(b.surfaces) + list(b.notes))
        now = ([f"{lead.get(c.level, 'Check of')} {c.subject}: {c.text}" for c in getattr(self, "checks", [])
                if getattr(c, "log", True)]             # (B-127: "No driver defined" stays in the tree)
               + [f"Error in {n}: {e}" for n, e in b.errors.items()])
        shown = getattr(self, "_logged_checks", set())
        model_lines = getattr(self, "_logged_model_checks", set())
        for t in geo:
            if t not in model_lines:
                self.work.message(t)
        for t in now:
            if t not in shown:
                self.work.message(t)
        self._logged_checks = set(now)
        self._logged_model_checks = model_lines | set(geo)
        self.show_tier0(switch=False)
        self.results.set_space(len(self.definition.planes()))
        self.results.set_signal(self.definition.signal)
        if self.signal_editor is not None and self.center_stack.currentWidget() is self.signal_editor:
            self.signal_editor.load(self.definition.signal)
            if getattr(self.signal_editor, "_view_key", None) != self._chain_view_key():
                self._chain_view_follow(switched=True)   # another project's chain in view: its own view
        if "dsp_bypass" in self.actions:
            self.actions["dsp_bypass"].blockSignals(True)
            self.actions["dsp_bypass"].setChecked(bool((self.definition.signal or {}).get("bypass")))
            self.actions["dsp_bypass"].blockSignals(False)
        self.follow_chain()                              # a chain edit: the curves follow, no run (B-219)
        self._tier1_follow()
        self._restored_follow()                          # results opened with the project (B-099)
        if getattr(self, "analyses", None) is not None:
            self.analyses.refresh()                      # the up-to-date ticks: an edit or its Ctrl+Z (7.12)

    def _region_kinds(self):
        if self.build is None:
            return {}
        if self.tier1_model is not None and self.tier1_key == geometry_key(self.definition, self._model_settings()):
            return {n: r.kind for n, r in self.tier1_model.regions.items()}
        from ..engine.tier1 import region_kinds
        return region_kinds(self.build, self.definition)

    def _tier2_fallbacks(self) -> dict:
        """{air space: (Tier 1 kind, reason)}: spaces set to Tier 2 that the last run solved as Tier 1 (stopped,
        failed, refused, not computed), for the tree."""
        refused = self._tier2_refused_fallbacks()       # known before a run: a group with no terminal
        m = self.tier1_model
        st = getattr(m, "tier2", None) if m is not None else None
        if st is None or self.tier1_key != geometry_key(self.definition, self._model_settings()):
            return refused
        out = dict(refused)
        for g in {*st.records, *st.reasons}:
            rec = st.records.get(g)
            if rec is not None and len(rec["f"]):
                continue
            for n in g:
                if n in m.regions:
                    out[n] = ("line" if m.regions[n].kind == "line" else "chamber", st.reasons.get(g, "not computed"))
        return out

    def _setup_checks(self):
        """T1-T3 (engine.assistant): shown on the tree's air spaces and drivers, and in the log."""
        if self.build is None:
            return []
        from ..engine.assistant import setup_checks
        model = self.tier1_model if self.tier1_key == geometry_key(self.definition, self._model_settings()) else None
        try:
            p = self.paths_current()
            return setup_checks(self.build, self.definition, model, paths_checks=p.checks if p is not None else None)
        except Exception:                                # noqa: BLE001 - checks are advisory
            return []

    def _refresh(self):
        self.checks = self._setup_checks()
        lv = {"error": "error", "warning": "warning", "info": "note"}
        self.tree.checks = {}
        self.view.default_ear, self.tree.default_ear = self.listening_point(1.0)
        self.tree.paths, self.tree.colours = self.paths_current(), self.path_colours()
        pd_ = getattr(self, "paths_dialog", None)
        if pd_ is not None:
            try:
                p = getattr(self, "paths", None)         # out of date: the definition changed, or the panel shows
                if pd_.paths is not None and pd_.paths is getattr(self, "paths_run", None):   # older paths (the
                    pd_.set_stale(pd_.paths.key != self._paths_key())   # run's paths not yet shown: by their key)
                else:
                    pd_.set_stale(p is not None and (self.paths_current() is None or pd_.paths is not p))
            except RuntimeError:                         # the panel was replaced
                self.paths_dialog = None
        if getattr(self, "tier1_model", None) is None:   # no run since the open: the library update's warning
            for el, diff in (getattr(self, "_library_updated", None) or {}).items():
                self.tree.checks.setdefault(el, []).append(
                    ("warning", "Updated from the library since the last run. The results shown do not fit it."
                     + (f"\n{diff}" if diff else "")))
        for c in self.checks:                            # (one check for several drivers: on each row, B-127)
            for s in getattr(c, "subjects", None) or [c.subject]:
                self.tree.checks.setdefault(s, []).append(   # (the tooltip: the drivers a text counts, named)
                    (lv[c.level], c.text + (f"\n{c.detail}" if getattr(c, "detail", "") else "")))
        self.tree.healing = self.healing
        self._tier2_tree_state()                         # refused Tier 2 spaces, stored models matching no space
        self.tree.tier2_fallback = self._tier2_fallbacks()
        current = self.tier1_key == geometry_key(self.definition, self._model_settings())
        self.tree.tier2_ranges = self._tier2_space_ranges(self.tier1_model) if current else {}
        self.tree.tier2_whole = bool(current and self.tier1_model is not None
                                     and self._t2_model_def(self.tier1_model)[1] == "whole")
        self.quality_refresh(redraw=False)               # block K: the Model quality row, its Log line once
        self.tree.populate(self.doc, self.project.name if self.project else None, self.build, self.definition,
                           self._region_kinds(), keep_selection=not self._tool_open())
        self.view.set_overlays(self.build, self.definition)
        self.paths_view_follow()

    def _tool_open(self) -> bool:
        """An element tool (or the healing panel) in the side pane: its own highlight in the view, not the tree's."""
        dlg = getattr(self, "element_dialog", None)
        try:
            return dlg is not None and dlg.isVisible()
        except RuntimeError:                             # a closed dialog deletes itself
            return False

    def set_up_axis(self, axis: int):
        """Project up axis (View toolbar); a floor overrides it."""
        from .commands import SetUpAxis
        if axis != self.definition.up_axis:
            self.undo.push(SetUpAxis(self, axis))
            if self.doc is not None:                     # the user asked for another up axis: the views follow it
                self.view.set_view(getattr(self.view, "view_name", None) or "iso")

    def _apply_up(self, reorient=False):
        d = self.definition
        fl = next((f.name for f in d.of_kind("floor") if f.params.get("enabled", True)), None)
        sign = d.up_sign(self.doc.bbox if self.doc is not None else None)   # a floor above: -axis up (B-305)
        changed = (d.up(), sign) != (self.view.up_axis, self.view.up_sign)
        self.view.set_up(d.up(), fl, sign)
        if changed and reorient and self.doc is not None:
            self.view.set_view(self.view.view_name if getattr(self.view, "view_name", None) else "iso")

    def set_definition(self, d: Definition):
        """Called by the undo commands."""
        self.definition = d
        self.rebuild()
        self.dirty = True
        self._update_title()


    def trial_definition(self, element: Element, replace: str | None = None):
        """The definition with `element` added, or in place of `replace` (a tool's preview). A list: several elements,
        the first in place of `replace` (a Boundary tool interface made one per pair of spaces, B-120)."""
        d = self.definition.copy()
        els = list(element) if isinstance(element, (list, tuple)) else [element]
        for i, element in enumerate(els):
            if i == 0 and replace and d.get(replace):
                d.replace(replace, element)
            elif d.get(element.name):
                d.replace(element.name, element)
            else:
                d.add(element)
        return d

    def trial_build(self, element: Element, replace: str | None = None):
        return self._build_definition(self.trial_definition(element, replace))

    TRIAL_ASYNC_S = 1.0          # a model whose last build took this long (s) or more: a tool's trial build in a
    _last_build_s = 0.0          # worker, the window responsive meanwhile (P18b); None: always at once
    trial_job_ = None

    def trial_build_async(self, element: Element, replace: str | None, done):
        """A tool's trial build: returned at once from the cache or for a model that builds fast; else None, built in
        a worker process and passed to done(build, error text) when it is in. A newer pick cancels an older one's
        build; the result is kept in the cache, so Create builds nothing again."""
        d = self.trial_definition(element, replace)
        key = d.build_json()
        r = self._cache.get(key)
        if r is not None or self.TRIAL_ASYNC_S is None or self._last_build_s < self.TRIAL_ASYNC_S:
            return r if r is not None else self._build_definition(d)
        self.trial_cancel()
        from .jobs import build_job
        job = build_job(self.doc.path, d, parent=self)
        doc = self.doc
        self.trial_job_ = job

        def finished(res):
            if self.trial_job_ is job:
                self.trial_job_ = None
            if self.doc is not doc:                      # another model since
                return
            self._cache_put(key, res)
            done(res, None)

        def failed(text):
            if self.trial_job_ is job:
                self.trial_job_ = None
            if self.doc is doc:
                done(None, text)
        job.finished.connect(finished)
        job.failed.connect(failed)
        from PySide6.QtCore import QTimer               # started once the pick is drawn (the process launch
        QTimer.singleShot(0, lambda: self.trial_job_ is job and not job.done and job.start())   # waits for it)
        return None

    def trial_busy(self) -> bool:
        job = self.trial_job_
        return job is not None and not job.done

    def trial_cancel(self):
        """Stop a tool's trial build (a newer pick, the tool closed)."""
        job, self.trial_job_ = self.trial_job_, None
        if job is not None and not job.done:
            job.cancel()

    def trial_wait(self):
        """Create while the trial build runs: wait for it (wait cursor), so the tool commits on the full build.
        None: nothing to wait for; else how the wait ended: "done", "failed", or "cancelled" (the tool or the window
        closed meanwhile, a newer pick): the tool then commits nothing."""
        job = self.trial_job_
        if job is None or job.done:
            return None
        end = []
        job.finished.connect(lambda _r: end.append("done"))
        job.failed.connect(lambda _t: end.append("failed"))
        with self.busy_wait("Building model"):
            job.wait()
        return end[0] if end else "cancelled"

    def _cache_put(self, key, r):
        if len(self._cache) > 24:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = r

    def run_check(self):
        if self.doc is None:
            return
        self.rebuild()
        b = self.build
        from .panes import count
        lines = [f"Openings: {len(b.openings)}"] + [f"  • {o.shape}, {o.area * 1e4:.1f} cm²" for o in b.openings]
        lines += [f"Enclosed air regions: {sum(1 for r in b.regions if not r['exterior'])}"]
        warn = b.check["warnings"]
        infos = b.check.get("infos") or []
        text = (f"Model check: {count(len(b.openings), 'opening')}, "
                f"{count(sum(1 for r in b.regions if not r['exterior']), 'enclosed air region')}.")
        if b.openings:
            text += " Openings " + ", ".join(f"{o.shape} {o.area * 1e4:.1f} cm\u00b2" for o in b.openings) + "."
        text += "".join(f" Warning: {t.rstrip('.')}." for t in warn) if warn else " No warnings."
        text += "".join(f" Note: {t.rstrip('.')}." for t in infos)
        self.work.message(text)
        self.work.setCurrentWidget(self.work.log)        # the result in the Log (the tree shows the air spaces); a
        if warn:                                         # message box only when there is something to act on (A8)
            self._inform("Model check", "\n".join(lines + ["", "Warnings:"] + [f"  \u2022 {w}" for w in warn]))

    def _ask(self, dialog_cls, element=None):
        self.ensure_build()
        if self.view.secbar.isVisible():
            self.view.section_ok()
        dlg = dialog_cls(self, element)
        if dlg.exec() != QDialog.Accepted:
            return
        e = dlg.element()
        if element is None:
            self.undo.push(AddElement(self, e))
        else:
            self.undo.push(EditElement(self, element.name, e))

    def _modeless(self, dialog_cls, element=None):
        """Boundary and driver dialogs stay open while the user picks in the 3D view."""
        if self.doc is None:
            return None
        self.ensure_build()                              # an assembly's tool before its healing is decided
        if self.view.secbar.isVisible():                 # a tool opened in the section tool: keep the section (OK)
            self.view.section_ok()
        old, self.element_dialog = getattr(self, "element_dialog", None), None
        try:                                     # a closed dialog deletes itself (WA_DeleteOnClose)
            if old is not None and old.isVisible():
                old.reject()
        except RuntimeError:
            pass
        self.show_3d()                                   # element tools pick in the 3D view
        pre = [t for t in self.view.selected if t in self.doc.faces]   # a face selected before the tool opened
        self.view.show_air([])                           # a tool chosen: the tree's highlight of a space goes
        self.view.show_element([])
        dlg = dialog_cls(self, element if isinstance(element, Element) else None)
        dlg.committed.connect(lambda old, e: self.undo.push(AddElement(self, e) if old is None else EditElement(self, old, e)))
        if hasattr(dlg, "committed_many"):
            dlg.committed_many.connect(self._add_many)
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.finished.connect(lambda _: self.status_ready())
        if pre:                                          # a preselected face is the tool's: cleared when it closes
            dlg.finished.connect(lambda _: self.view.select_faces([]))
        self.dock_tool(dlg)                              # in the Acoustic Elements pane (audit A1)
        self.element_dialog = dlg
        if pre and not isinstance(element, Element) and hasattr(dlg, "preselect"):
            QApplication.processEvents()                 # the dialog drawn before the preselected face is worked on
            dlg.preselect(pre[0])                        # (it showed white for a second, V1)
        return dlg

    def _add_many(self, elements):
        """Several new elements from one dialog (drivers on several surfaces): one undo step."""
        from .commands import AddElements
        self.undo.push(AddElements(self, elements))

    def escape(self):
        """Esc in the 3D view (SolidWorks): the open tool clears its selection, then closes; with no tool the
        selection is cleared, then the section tool cancelled, then Isolate ended."""
        sl = getattr(getattr(self, "field", None), "slice", None)
        if sl is not None and sl.cancel_pending():       # a probe placed, its label not yet: not kept
            return
        dlg = getattr(self, "element_dialog", None)
        try:
            if dlg is not None and dlg.isVisible():
                getattr(dlg, "escape", dlg.reject)()      # every tool closes on Esc (VM 04.11.26: Environment)
                return
        except RuntimeError:                             # a closed dialog deletes itself
            self.element_dialog = None
        if self.view.selected:
            self.select_face(-1)
        elif self.view.secbar.isVisible():
            self.view.section_cancel()
        elif self.view.isolated is not None:
            self.view.isolate(None, [])

    def delete_in_view(self):
        """Delete in the 3D view: the probe whose label follows the mouse is deleted, its curve too."""
        sl = getattr(getattr(self, "field", None), "slice", None)
        if sl is not None:
            sl.delete_pending()

    def region_faces(self, name: str) -> set:
        """The model faces around an inside air space (from the build's points on its boundary faces)."""
        r = self.build.region(name) if self.build is not None else None
        if r is None or self.doc is None:
            return set()
        return self.view.faces_at_points(r.get("face_points", np.zeros((0, 3))))

    def plate_faces(self, centre, normal, thickness, bbox) -> list:
        """The faces of a plate (brace) in the displayed model: the two big faces, parallel and half its thickness off
        its mid-plane, inside its face's extent, and the edge faces next to them within its thickness (B-351: TH18's
        rounded ends)."""
        if self.doc is None:
            return []
        c, n = np.asarray(centre, float), np.asarray(normal, float)
        bb = np.asarray(bbox, float)
        pad = float(thickness) + 0.002
        out = []
        for t, f in self.doc.faces.items():
            if f.type != "Plane" or abs(np.dot(f.normal, n)) < 0.999:
                continue
            fc = np.asarray(f.centre, float)
            if abs(abs((fc - c) @ n) - thickness / 2) < 0.0008 and np.all(fc >= bb[:3] - pad) and np.all(fc <= bb[3:] + pad):
                out.append(int(t))
        nb = self.face_neighbours()
        edges = {e for t in out for e in nb.get(t, ()) if e not in out and self._in_slab(e, c, n, float(thickness))}
        return out + sorted(edges)

    def face_neighbours(self) -> dict:
        """face -> the faces that share an edge with it, in the displayed model (kept per model)."""
        if self.doc is None:
            return {}
        if getattr(self, "_nb_doc", None) is not self.doc:
            by_edge = {}
            for f, es in (getattr(self.doc, "display", None) or {}).get("face_edges", {}).items():
                for e in es:
                    by_edge.setdefault(int(e), set()).add(int(f))
            nb = {}
            for fs in by_edge.values():
                for f in fs:
                    nb.setdefault(f, set()).update(fs - {f})
            self._nb_doc, self._nb = self.doc, nb
        return self._nb

    def _in_slab(self, tag, c, n, thickness) -> bool:
        """The face lies within a plate's thickness: its box, seen along the plate's normal, between its two faces;
        not a face parallel to them."""
        f = self.doc.faces.get(tag)
        if f is None or (f.type == "Plane" and abs(np.dot(f.normal, n)) >= 0.999):
            return False
        b = np.asarray(f.bbox, float)
        X = np.array([[b[0 + 3 * i], b[1 + 3 * j], b[2 + 3 * k]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        d = (X - c) @ n
        return bool(np.all(np.abs(d) <= thickness / 2 + 0.0005))

    def plate_of_edge(self, tag) -> int | None:
        """The big face of the plate whose edge face `tag` is (a rounded end between two parallel faces 3-60 mm
        apart, within their thickness), the larger of the two, or None (B-351)."""
        if self.doc is None or tag not in self.doc.faces:
            return None
        nb = [t for t in self.face_neighbours().get(int(tag), ()) if self.doc.faces[t].type == "Plane"]
        best = None
        for i, a in enumerate(nb):
            fa = self.doc.faces[a]
            for b_ in nb[i + 1:]:
                fb = self.doc.faces[b_]
                if abs(np.dot(fa.normal, fb.normal)) < 0.999:
                    continue
                n = np.asarray(fa.normal, float)
                t = abs(float((np.asarray(fb.centre) - np.asarray(fa.centre)) @ n))
                if not 0.003 <= t <= 0.060:
                    continue
                c = 0.5 * (np.asarray(fa.centre, float) + np.asarray(fb.centre, float))
                c = c - ((c - np.asarray(fa.centre)) @ n) * n + 0.5 * ((np.asarray(fb.centre) - np.asarray(fa.centre)) @ n) * n
                if not self._in_slab(int(tag), c, n, t):
                    continue
                big = a if fa.area >= fb.area else b_
                if best is None or self.doc.faces[big].area > self.doc.faces[best].area:
                    best = big
        return best

    def element_selected(self, name: str):
        """An element selected in the tree: its surfaces drawn through the cabinet, so it is clear where it is (as
        with its dialog open); a brace shows its plate alone (VM5: the air it sits in, tinted too, turned half the
        model blue; the tree names the space)."""
        b = self.build
        names = [name] + [port_end(name, k) for k in PORT_ENDS]
        names += [n for n, s in (b.surfaces.items() if b is not None else ()) if s.get("parent") == name]   # B-119
        self.view.show_element([b.surfaces[n].get("mesh") for n in names if n in b.surfaces] if b is not None else [])
        br = b.braces.get(name) if b is not None else None
        if br is None:
            self.view.show_air([])
            return
        self.view.show_air([], self.plate_faces(br["centre"], br["normal"], br["thickness"], br["bbox"]))

    def elements_selected(self, names: list):
        """Several elements selected in the tree (Ctrl / Shift+click): all their surfaces drawn."""
        b = self.build
        ns = [x for n in names for x in [n] + [port_end(n, k) for k in PORT_ENDS]]
        ns += [n for n, s in (b.surfaces.items() if b is not None else ()) if s.get("parent") in names]   # B-119
        self.view.show_air([])
        self.view.show_element([b.surfaces[n].get("mesh") for n in ns if n in b.surfaces] if b is not None else [])

    def region_selected(self, name: str):
        """An air space selected in the tree: its own air tinted through the cabinet (not whole model faces)."""
        self.view.show_element([])
        r = self.build.region(name) if self.build is not None and name else None
        if r is None:
            self.view.show_air([])
        elif r.get("mesh") is not None:
            self.view.show_air([], mesh=r["mesh"])
        else:
            self.view.show_air(self.region_faces(name))

    def regions_selected(self, names: list):
        """Several air spaces selected at once (the tree's slivers folder): all of them tinted through the cabinet."""
        self.view.show_element([])
        rs = [r for r in (self.build.region(n) for n in names) if r is not None] if self.build is not None else []
        ms = [r["mesh"] for r in rs if r.get("mesh") is not None and len(r["mesh"]["triangles"])]
        if ms:
            n0 = np.cumsum([0] + [len(m["points"]) for m in ms])
            self.view.show_air([], mesh=dict(points=np.vstack([m["points"] for m in ms]),
                                             triangles=np.vstack([np.asarray(m["triangles"]) + k
                                                                  for m, k in zip(ms, n0)])))
        else:
            self.view.show_air(set().union(*(self.region_faces(r["name"]) for r in rs)) if rs else [])

    def isolate_region(self, name: str):
        """Show only the faces around one air space (right-click on the space in the tree); "" ends Isolate."""
        if not name:
            self.view.isolate(None, [])
            return
        r = self.build.region(name) if self.build is not None else None
        if r is None or self.doc is None:
            return
        tags = self.view.faces_at_points(r.get("face_points", np.zeros((0, 3))))
        if not tags:
            self.work.message(f"{name}: no model faces found around this space")
            return
        self.view.isolate(name, tags)
        self.st_main.setText(f"Isolate: {name}, {len(tags)} faces. Esc or right-click > Exit Isolate ends it.")

    def add_boundary(self, element=None):
        return self._modeless(BoundaryDialog, element)

    def add_driver(self, element=None):
        return self._modeless(DriverDialog, element)

    def add_passive_radiator(self, element=None):
        from .dialogs import PassiveRadiatorDialog
        return self._modeless(PassiveRadiatorDialog, element)

    def add_port(self, element=None):
        return self._modeless(PortDialog, element)

    def add_brace(self, element=None):
        from .dialogs import BraceDialog
        return self._modeless(BraceDialog, element)

    def brace_from_detected(self, pl: dict, mode: str):
        """A plate the model check sensed, defined as a brace (tree: right-click a detected plate)."""
        e = Element("brace", self.definition.unique_name("Brace 1"),
                    dict(face=dict(centre=pl["face_centre"], area=pl["face_area"]), mode=mode))
        self.undo.push(AddElement(self, e))
        return e

    def braces_from_detected(self, pls: list, mode: str):
        """Several sensed plates defined as braces in one undo step (tree: multi-select, right-click)."""
        from .commands import AddElements
        d, out = self.definition.copy(), []
        for pl in pls:
            e = Element("brace", d.unique_name("Brace 1"), dict(face=dict(centre=pl["face_centre"], area=pl["face_area"]),
                                                               mode=mode))
            d.add(e)
            out.append(e)
        if out:
            self.undo.push(AddElements(self, out))
        return out


    def edit_environment(self):
        """The Environment dialog (ribbon, the tree's Environment folder or a plane in it): full / half / quarter /
        eighth space in one step; replaces the separate Floor and Wall tools."""
        if self.doc is None:
            return None
        self.ensure_build()
        from .commands import SetEnvironment
        from .environment import EnvironmentDialog, space_text
        self.show_3d()
        old = getattr(self, "element_dialog", None)      # one tool at a time in the side pane
        try:
            if old is not None and old.isVisible():
                old.reject()
        except RuntimeError:
            pass
        dlg = EnvironmentDialog(self)
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        self.environment_dialog = self.element_dialog = dlg

        def done(code):
            if code and not any(e.kind == "floor" for e in dlg.planes()) and dlg.up != self.definition.up_axis:
                self.set_up_axis(dlg.up)                 # full space: the up axis chosen in the tool
            if code:
                new = dlg.planes()
                old = [e for e in self.definition.elements if e.kind in ("floor", "wall")]
                if [(e.kind, e.params.get("axis"), round(e.params.get("value", 0), 6)) for e in new] != \
                        [(e.kind, e.params.get("axis"), round(e.params.get("value", 0), 6)) for e in old]:
                    self.undo.push(SetEnvironment(self, new, f"Environment: {space_text(dlg.current())}"))
        dlg.finished.connect(done)
        dlg.finished.connect(lambda _: self.status_ready())
        self.dock_tool(dlg)                              # a tool: picks faces in the view (doc 3 N1)
        return dlg

    def set_space(self, n: int):
        """The Results space switch: n planes (0 full, 1 half, 2 quarter, 3 eighth space), the planes there are kept
        where they fit; the results are marked for an update (Run)."""
        from .commands import SetEnvironment
        from .environment import SPACES, default_rows, planes, rows_of
        if self.doc is None or len(self.definition.planes()) == n:
            return
        rows = default_rows(n, rows_of(self))
        self.undo.push(SetEnvironment(self, planes(self, rows), f"Environment: {SPACES[n].lower()}"))

    def add_floor(self, element=None):
        return self._modeless(FloorDialog, element)

    def add_wall(self, element=None):
        return self._modeless(WallDialog, element)

    def add_ear(self, element=None):
        """The ear tool, docked like the others (it was a modal window)."""
        if self.doc is None:
            return None
        element = element if isinstance(element, Element) else None
        self.show_3d()
        old = getattr(self, "element_dialog", None)
        try:
            if old is not None and old.isVisible():
                old.reject()
        except RuntimeError:
            pass
        dlg = EarDialog(self, element)
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.accepted.connect(lambda: self.undo.push(AddElement(self, dlg.element()) if element is None
                                                    else EditElement(self, element.name, dlg.element())))
        dlg.finished.connect(lambda _: self.status_ready())
        self.dock_tool(dlg)
        self.element_dialog = dlg
        return dlg

    def edit_element(self, name: str):
        e = self.definition.get(name)
        if e is None:
            return
        if e.kind == "boundary":
            self.add_boundary(e)
        elif e.kind == "driver":
            self.add_driver(e)
        elif e.kind == "passive_radiator":
            self.add_passive_radiator(e)
        elif e.kind == "port":
            self.add_port(e)
        elif e.kind == "brace":
            self.add_brace(e)
        elif e.kind in ("floor", "wall"):
            self.edit_environment()
        else:
            self.add_ear(e)

    _section_cache: dict = {}

    def section_pieces(self, point, normal):
        """Pieces of inside air on a plane (m), cached per model and plane."""
        from ..engine.definition import section_pieces
        key = (str(self.doc.path), tuple(np.round(point, 6)), tuple(np.round(normal, 6)))
        if key not in self._section_cache:
            with self.busy_wait("Section: air pieces"):
                if len(self._section_cache) > 16:
                    self._section_cache.pop(next(iter(self._section_cache)))
                b = self._build_res                      # the openings of the model's build, not found again (B-170)
                self._section_cache[key] = section_pieces(self.doc.path, point, normal,
                                                          openings=getattr(b, "openings", None))
        return self._section_cache[key]

    PIECES_ASYNC = True              # B-240: a plane moved in a tool finds its pieces in a worker process

    def section_pieces_later(self, point, normal, done) -> bool:
        """The pieces on a plane for a tool whose plane moves (the drag arrow, the offset): True when they are known
        (section_pieces returns them at once). Else they are found in a worker process and done(point, normal) is
        called when they are in. A newer plane replaces a request still running. The view stays free meanwhile:
        on the large model each plane took 3 s, and every pause in a drag froze the window for that long."""
        key = (str(self.doc.path), tuple(np.round(point, 6)), tuple(np.round(normal, 6)))
        if key in self._section_cache or not self.PIECES_ASYNC or self.TRIAL_ASYNC_S is None:
            return True                                  # (known, or found at once: tests and scripts)
        job = getattr(self, "_pieces_job", None)
        if job is not None and not job.done:
            if getattr(self, "_pieces_key", None) == key:
                self._pieces_done = done
                return False
            job.cancel()
        from .jobs import pieces_job
        b = self._build_res
        job = pieces_job(self.doc.path, np.asarray(point, float), np.asarray(normal, float),
                         openings=getattr(b, "openings", None), parent=self)
        self._pieces_job, self._pieces_key, self._pieces_done = job, key, done
        doc = self.doc

        def arrived(pieces):
            if self.doc is not doc:
                return
            if len(self._section_cache) > 16:
                self._section_cache.pop(next(iter(self._section_cache)))
            self._section_cache[key] = pieces
            cb = self._pieces_done
            self._pieces_job = self._pieces_done = None
            if cb is not None:
                cb(point, normal)

        def failed(text):
            self._pieces_job = None
            self.work.message(f"Section: the pieces of air not found. {text}")
        job.finished.connect(arrived)
        job.failed.connect(failed)
        job.start()
        return False

    def rename_region(self, caps, current):
        from ..engine.definition import list_names
        name, ok = QInputDialog.getText(self, "Name air region", f"Air region bounded by {list_names(caps) or 'no boundaries'}:",
                                        text=current)
        if ok and name.strip() and name.strip() != current:
            self.undo.push(RenameRegion(self, caps, name.strip()))

    def name_regions(self, *_):
        self.ensure_build()
        if self.build is None:
            return
        for r in self.build.regions:
            if not r["exterior"] and r["volume"] >= 1e-5:
                self.rename_region(r["caps"], r["name"])

    def timing_file(self):
        """Measured run times of Tier 1 jobs on this machine (the estimate learns from them)."""
        base = QStandardPaths.writableLocation(QStandardPaths.AppDataLocation) or str(Path.home() / ".solidwaves")
        return Path(base) / "tier1_timing.json"

    def settings_file(self):
        base = QStandardPaths.writableLocation(QStandardPaths.AppDataLocation) or str(Path.home() / ".solidwaves")
        return Path(base) / "settings.json"

    def load_user_settings(self):
        """Per-user preferences (File > Settings), read at start-up and applied to the window."""
        from . import settings as S
        notes = []
        self.user_settings = S.load(self.settings_file(), notes)
        for t in notes:                                  # a stored setting changed once by a new build (B-328)
            self.work.message(t)
        self._settings_notes = notes                     # said again once after the first model clears the Log
        try:
            S.apply(self, self.user_settings)
        except Exception as ex:                          # noqa: BLE001 - a bad value must not stop the start
            self.work.message(f"Settings not applied. {errors.reason(ex)}")
        return self.user_settings

    def show_at_start(self):
        """The app's first show: maximised (the user, 22.11: "The window opens full screen"), or restored at the size
        and place the user left it. Kept when the window closes."""
        from PySide6.QtCore import QRect
        from . import settings as S
        from .dialog_base import place_main
        s = S.load(self.settings_file())
        r = s.get("window_rect") or []
        place_main(self, QRect(*[int(x) for x in r]) if len(r) == 4 else None)
        self._keep_window = True
        if s.get("window_max", True):
            self.showMaximized()
        else:
            self.show()

    def _keep_window_state(self):
        """Closing: maximised or not, and the restored size and place, for the next start (show_at_start)."""
        if not getattr(self, "_keep_window", False):
            return
        from . import settings as S
        g = self.normalGeometry() if self.isMaximized() or self.isFullScreen() else self.geometry()
        vals = {"window_max": bool(self.isMaximized() or self.isFullScreen()),
                "window_rect": [g.x(), g.y(), g.width(), g.height()]}
        try:
            if any(S.load(self.settings_file()).get(k) != v for k, v in vals.items()):
                S.save(self.settings_file(), vals)
        except OSError:                                  # a read-only folder: the next start maximised again
            pass

    def _settings_notes_again(self):
        """The start's settings notes (B-328) after the first model cleared the Log: the user sees them with it."""
        for t in getattr(self, "_settings_notes", None) or []:
            self.work.message(t)
        self._settings_notes = []

    # ---- Replace geometry (Settings > Geometry) ---------------------------------------------------
    def geometry_options_changed(self):
        """Settings > Geometry: File > Replace geometry on or off, the STEP watch."""
        s = getattr(self, "user_settings", {}) or {}
        on = bool(s.get("replace_geometry"))
        a = self.actions["replace_geometry"]
        a.setEnabled(on and self.doc is not None)
        a.setToolTip("Load a new STEP of the same cabinet and keep the definition" if on else
                     "Switch it on in File > Settings > Geometry")
        self._watch_step(on and bool(s.get("watch_step")))

    def _watch_step(self, on: bool):
        from PySide6.QtCore import QFileSystemWatcher, QTimer
        if not hasattr(self, "_step_watch"):
            self._step_watch = QFileSystemWatcher(self)
            self._step_timer = QTimer(self)
            self._step_timer.setSingleShot(True)
            self._step_timer.setInterval(1500)           # CAD writes in pieces: wait until the file is quiet
            self._step_timer.timeout.connect(self._step_changed)
            self._step_watch.fileChanged.connect(lambda _p: self._step_timer.start())
        w = self._step_watch
        if w.files():
            w.removePaths(w.files())
        src = getattr(self, "source_step", None)
        if on and src is not None and Path(src).exists():
            if self.doc is not None and Path(self.doc.path).resolve() == Path(src).resolve():
                self.doc.path = self._private_copy(src)  # the next export must not overwrite the model in use
            w.addPath(str(src))

    @staticmethod
    def _private_copy(path) -> Path:
        """A copy of a STEP in the session's work folder (a project keeps its own in geometry/)."""
        import shutil
        from ..project import _work_dir
        dest = _work_dir() / "geometry" / Path(path).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if Path(path).resolve() != dest.resolve():      # the model in use may be the copy already
            shutil.copy2(path, dest)
        return dest

    def _step_changed(self):
        src = getattr(self, "source_step", None)
        if src is None or not Path(src).exists():
            return
        if str(src) not in self._step_watch.files():     # saved by replacing the file: watch the new one
            self._step_watch.addPath(str(src))
        self.work.message(f"{Path(src).name} changed on disk. Replacing the geometry.")
        self.replace_geometry(src)

    def _ask_replace(self, *_):
        from PySide6.QtWidgets import QFileDialog
        start = str(getattr(self, "source_step", None) or (self.doc.path if self.doc else ""))
        path, _ = QFileDialog.getOpenFileName(self, "Replace geometry", start, "STEP files (*.step *.stp *.STEP *.STP)")
        if path:
            self.replace_geometry(path)

    def replace_geometry(self, path):
        """Match the definition to a new STEP, show the Review box; Replace applies it (one undo step). A healed
        assembly: the new export is healed the same way first (in the background), then matched."""
        if self.doc is None:
            return None
        if self.healing:
            return self._heal_replace(path)
        if self.facets:                                  # simplified: each new export simplified the same way
            return self._facets_replace(path)
        return self._replace_review(path)

    def _replace_review(self, path, source=None, healing=None, facets=None):
        """The Review box for `path` (a STEP, or the healed solid of the export `source`)."""
        from ..engine.rebind import Tolerance, rebind
        from .commands import KEEP, ReplaceGeometry
        from .replace_dialog import ReplaceDialog
        s = getattr(self, "user_settings", {}) or {}
        tol = Tolerance(float(s.get("tol_mm", 25)), float(s.get("tol_area", 50)), float(s.get("tol_deg", 5)))
        try:
            with self.busy_wait("Matching geometry"):
                d, rows = rebind(self.doc.path, path, self.definition, tol)
        except Exception as ex:                          # noqa: BLE001 - an unreadable STEP
            self._inform("Replace geometry", f"{Path(path).name} could not be matched. {type(ex).__name__}: {ex}")
            return None
        dlg = ReplaceDialog(self, self.doc.path, path, d, rows,
                            names=None if source is None else (Path(getattr(self, "source_step", None) or self.doc.path).name,
                                                               f"{Path(source).name}, healed"))
        self.replace_dialog = dlg
        dlg.accepted.connect(lambda: self.undo.push(ReplaceGeometry(self, path, dlg.definition, source=source,
                                                                    healing=KEEP if healing is None else healing,
                                                                    facets=KEEP if facets is None else facets)))
        if getattr(self, "_no_prompt", False):
            dlg.show()
            return dlg
        dlg.exec()
        return dlg

    def _swap_geometry(self, new_path, definition, doc=None, source=None):
        """The command's work: the new STEP (into the project, the old one kept as <name>.prev.step) or a document
        from before (undo), with its definition; the current result kept for Compare, the results out of date.
        `source`: the export watched from now on when `new_path` is its healed solid."""
        import shutil
        self._heal_close_dialog("Healing: closed, the geometry changed")   # it was for the assembly before
        fresh = doc is None                              # a new STEP, not one from before (undo)
        if doc is None:
            src = Path(new_path)
            self.source_step = Path(source) if source is not None else src   # the export watched from now on
            if self.project is not None:
                geo = self.project.folder / "geometry"
                dest = geo / src.name
                cur = Path(self.doc.path)
                if dest.exists() and dest.resolve() == cur.resolve():   # the same file name: the old one set aside
                    prev = geo / f"{cur.stem}.prev{cur.suffix}"
                    shutil.copy2(cur, prev)
                    self.doc.path = prev
                if src.resolve() != dest.resolve():
                    shutil.copy2(src, dest)
                path = dest
            else:
                path = self._private_copy(src)
            doc = self._load_geometry(path, f"Loading {Path(path).name}")
        if self.project is not None:
            self.project.geometry = Path(doc.path).relative_to(self.project.folder).as_posix() \
                if Path(doc.path).is_relative_to(self.project.folder) else str(doc.path)
        r = getattr(self, "tier1_result", None)      # (B-162, the user 21.11: no automatic analysis rows. The run
        self.stop_analysis()                         # stays shown, out of date, until Run; Save analysis keeps it)
        self._cache = {}
        self.tier1_key, self.tier1_store = None, {}
        self.paths, self.paths_run, self._paths_mode_before = None, None, None
        self.work.reset_paths()
        self.definition = definition
        self._result_definition = definition.copy()      # the next run is compared with the kept one only
        self._set_doc(doc)
        self.rebuild()
        if r is not None and getattr(self.results, "result", None) is not None:
            self.mark_out_of_date("Out of date: Run to update", "The geometry changed. Run to update the results.")
        self.dirty = True
        self._update_title()
        self.work.message(f"Geometry: {Path(doc.path).name}" + (". The results are out of date until Run."
                                                                 if r is not None else ""))
        self.geometry_options_changed()
        if fresh:                                        # a healed solid or a new export: faceted panels named in the
            self.tree.facets_offer = False               # Log with the way to simplify them (window_facets)
            self._facets_after_open()
        return doc

    def _tabs_arranged(self, order, hidden):
        """The results tabs moved, hidden or shown (right-click on the tab bar): remembered for the next start."""
        if getattr(self, "_no_prompt", False) and not getattr(self, "_keep_tabs", False):
            return                                       # tests leave the user's settings alone
        from . import settings as S
        self.user_settings = {**getattr(self, "user_settings", {}), "tabs_order": order, "tabs_hidden": hidden}
        try:
            S.save(self.settings_file(), dict(tabs_order=order, tabs_hidden=hidden))
        except OSError as ex:
            self.work.message(f"Settings not saved. {errors.reason(ex)}")

    def _smoothing_changed(self, n):
        """Right-click on the SPL plot > Smoothing: remembered for the next start."""
        if getattr(self, "_no_prompt", False) and "settings_file" not in vars(self):
            return                                       # tests leave the user's settings alone
        from . import settings as S
        self.user_settings = {**(getattr(self, "user_settings", None) or {}), "spl_smoothing": int(n)}
        try:
            S.save(self.settings_file(), dict(spl_smoothing=int(n)))
        except OSError as ex:
            self.work.message(f"Settings not saved. {errors.reason(ex)}")

    def settings_dialog(self, *_):
        from .settings_dialog import SettingsDialog
        dlg = SettingsDialog(self)
        if getattr(self, "_no_prompt", False):
            return dlg
        dlg.exec()
        return dlg

    def apply_settings(self, edge_px: int):
        self.view.EDGE_PX = int(edge_px)
        self._write_settings(edge_px=int(edge_px))

    def _write_settings(self, **kw):
        """Merge into the per-user settings file (edge pick sensitivity, recent projects)."""
        import json
        try:
            p = self.settings_file()
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:                            # noqa: BLE001 - none yet
                d = {}
            d.update(kw)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(d), encoding="utf-8")
        except OSError as ex:
            self.work.message(f"Settings not saved. {errors.reason(ex)}")

    RECENT = 8

    def recent_projects(self) -> list[str]:
        import json
        try:
            d = json.loads(self.settings_file().read_text(encoding="utf-8"))
        except Exception:                                # noqa: BLE001
            return []
        return [x for x in d.get("recent", []) if Path(x).exists()]

    def _remember_recent(self):
        if getattr(self, "_no_prompt", False) or self.project is None:   # tests leave the user's list alone
            return
        loc = str(self.project.location)
        self._write_settings(recent=([loc] + [x for x in self.recent_projects() if x != loc])[:self.RECENT])

    def _fill_recent(self):
        m = self.recent_menu
        m.clear()
        items = self.recent_projects()
        for x in items:
            a = m.addAction(Path(x).name.replace("&", "&&"),       # '&' in a file name: no mnemonic
                            lambda x=x: self.confirm_discard("opening another project")
                            and self._guarded(f"Open {Path(x).name}", self.open_project, x))
            a.setToolTip(x)
        if not items:
            m.addAction("No recent projects").setEnabled(False)

    def user_library_file(self):
        base = QStandardPaths.writableLocation(QStandardPaths.AppDataLocation) or str(Path.home() / ".solidwaves")
        return Path(base) / "drivers.json"

    def _ribbon_menu(self, button, pos, kind):
        from PySide6.QtWidgets import QMenu
        m = QMenu(self)
        m.addAction("Library...", lambda: self.open_library(kind))
        m.exec(button.mapToGlobal(pos))

    def open_library(self, kind=None):
        """The library window on its own (Tools, a ribbon right-click); Use starts a new driver or passive radiator
        with the chosen entry."""
        from .library_dialog import LibraryDialog
        dlg = LibraryDialog(self, kind)
        self.library_dialog = dlg

        def use(name, entry):
            tool = self.add_passive_radiator() if entry.get("type") == "passive_radiator" else self.add_driver()
            if tool is not None:
                tool.use_entry(name, entry)
        dlg.chosen.connect(use)
        dlg.show()
        return dlg

    def driver_library(self) -> dict:
        return load_library_entries(self.user_library_file())

    PR_KEYS = ("Sp", "Mmp", "Cmp", "Rmp", "Xmech", "disk_mass", "disks")

    def library_entries_saved(self, entries: dict, renamed: dict | None = None) -> list[str]:
        """Library entries saved or imported ({name: entry}): the open Driver / PR tool takes them at once, and every
        driver and passive radiator of the project using one (by its entry name, or by the old name of an entry
        renamed, {old: new}) takes the new values, in one undo step, with one Log line naming them. The results follow
        the edit as any other (re-solved, or marked out of date when the geometry changed)."""
        from .commands import UpdateFromLibrary
        if not entries:
            return []
        dlg = getattr(self, "element_dialog", None)      # an open tool: its library cache and fields refreshed
        if self._tool_open() and hasattr(dlg, "_lib_saved"):
            for n, e in entries.items():
                dlg._lib_saved(n, e)
        if self.doc is None:
            return []
        alias = {o: n for o, n in (renamed or {}).items() if n in entries}
        changes, used = self._library_changes(entries, alias)
        if not changes:
            return []
        names = ", ".join(sorted(used))
        self.undo.push(UpdateFromLibrary(self, changes, f"Update from library: {names}"))
        was = [o for o, n in alias.items() if n in used]
        self.work.message(f"Library {names} saved" + (f", renamed from {', '.join(was)}" if was else "") +
                          f". Updated {', '.join(changes)}.")
        return list(changes)

    def _library_changes(self, entries: dict, alias: dict) -> tuple[dict, set]:
        """({element: (param key, new value)}, {entry names used}): the drivers and passive radiators whose copy of an
        entry in `entries` (or of an old name in `alias`, {old: new}) differs from it."""
        from ..engine.driver import element_driver, same_driver
        changes, used = {}, set()
        for el in self.definition.elements:
            key = {"driver": "driver", "passive_radiator": "pr"}.get(el.kind)
            if key is None:
                continue
            old = el.params.get(key) or {}
            nm = alias.get(old.get("name"), old.get("name"))
            e = entries.get(nm)
            if e is None or (e.get("type") == "passive_radiator") != (key == "pr"):
                continue
            if key == "driver":
                new = element_driver(dict(e, name=nm), old)
                differs = not same_driver(old, new)
            else:
                new = dict(old, name=nm, **{k: e.get(k) for k in self.PR_KEYS if k in e})
                differs = any(new.get(k) != old.get(k) for k in self.PR_KEYS)
            if differs or nm != old.get("name"):
                changes[el.name] = (key, new)
                used.add(nm)
        return changes, used

    def _sync_library_on_open(self):
        """A project opened: drivers and passive radiators take the library's current values of their entry (the user,
        09.11: always fresh data from the library), as one undo step with a Log line. Elements with values changed by
        hand ("<entry> (modified)") and entries no longer in the library keep their copy. The results saved with the
        project stay; until the next run the updated elements carry a warning in the tree saying what changed, and
        the results are out of date with that reason (the user, 17.11; B-113). A driver with a fitted coil the entry
        does not match keeps its values, and the Log offers the library's (B-333, 3.12). Returns the elements
        updated."""
        from ..engine.passive import load_pr_entries
        from .commands import UpdateFromLibrary
        from .element_dialogs import MODIFIED
        self._library_updated = {}
        names = set()
        for el in self.definition.elements:
            key = {"driver": "driver", "passive_radiator": "pr"}.get(el.kind)
            nm = (el.params.get(key) or {}).get("name") if key else None
            if nm and not nm.endswith(MODIFIED):
                names.add(nm)
        if not names:
            return []
        try:
            lib = {**self.driver_library(), **load_pr_entries(self.user_library_file())}
        except Exception as ex:                          # noqa: BLE001 - an unreadable library file
            self.work.message(f"Library not read. The project keeps its driver values. {type(ex).__name__}: {ex}")
            return []
        entries = {n: dict(lib[n], name=n) for n in names if n in lib}
        changes, used = self._library_changes(entries, {})
        for el in self._fitted_coils_kept(changes):      # B-333: a fitted coil stays, the library's is offered
            changes.pop(el)
        used = {new.get("name") for _key, new in changes.values()}
        if not changes:
            return []
        for el, (key, new) in changes.items():          # what changed, for the tree's warning and the results
            old = (self.definition.get(el).params.get(key) or {}) if self.definition.get(el) is not None else {}
            self._library_updated[el] = _library_diff(old, new)
        self.undo.push(UpdateFromLibrary(self, changes, f"Library values on open: {', '.join(sorted(used))}"))
        self.dirty = True
        from .results import _names_text
        self.work.message(f"{_names_text(list(changes))} updated from the library: {', '.join(sorted(used))}. "
                          "The results shown are from the values before. Run to update them.")
        return list(changes)

    def _fitted_coils_kept(self, changes: dict) -> list[str]:
        """B-333: the drivers in `changes` whose fitted coil, L2 and R2, the library's entry does not match keep the
        project's values on open. A built-in entry or another computer's library of the same name does not replace a
        fit. One Log line per entry offers the library's values. Returns those drivers."""
        from ..engine.driver import fitted_coil_kept
        from .results import _names_text
        kept = {}
        for el, (key, new) in changes.items():
            e = self.definition.get(el)
            old = (e.params.get(key) or {}) if e is not None else {}
            if key == "driver" and fitted_coil_kept(old, new):
                kept.setdefault(new.get("name"), []).append((el, old, new))
        for nm, items in kept.items():
            diff = _library_diff(items[0][1], items[0][2])
            who = _names_text([el for el, _o, _n in items])
            self.work.message(f"{who} {'keeps' if len(items) == 1 else 'keep'} the project's fitted coil. "
                              f"Library entry {nm} differs" + (f", {diff}." if diff else ".") +
                              " To use it, open Driver Library in the Driver tool and click Use.")
        return [el for items in kept.values() for el, _o, _n in items]

    def save_driver_to_library(self, entry: dict):
        """The Driver / PR tool's Save to my library: the entry written, and the elements using it take its values
        (one undo step, one Log line, as a save in the library window)."""
        save_user_entry(self.user_library_file(), entry)
        self.library_entries_saved({entry["name"]: entry})

    def import_drivers(self, *_, paths=None):
        """Add driver files of other programs (WinISD .wdr) to the user's driver library."""
        from ..engine.driver_import import import_driver_file
        if paths is None:
            from .dialog_base import dialog_dir, remember_dir
            paths, _ = QFileDialog.getOpenFileNames(self, "Import driver files", dialog_dir(self, "driver_files"),
                                                    "WinISD driver (*.wdr)")
            remember_dir(self, "driver_files", paths)
        ok, bad, saved = [], [], {}
        for p in paths:
            try:
                e = import_driver_file(p)
                save_user_entry(self.user_library_file(), e)   # the elements follow below, all in one step
                ok.append(e["name"])
                saved[e["name"]] = e
            except (OSError, ValueError) as ex:
                bad.append(f"{Path(p).name}: {ex}")
        if ok:
            self.work.message(f"Added to the driver library: {', '.join(ok)}." if len(ok) <= 3 else
                              f"{len(ok)} drivers added to the driver library.")
            self.library_entries_saved(saved)            # elements using a replaced entry take its new values
        for b in bad:
            self.work.message(f"Not added to the driver library. {b}")
        if bad and not getattr(self, "_no_prompt", False):
            QMessageBox.warning(self, "Import driver files", "\n".join(bad))
        return ok, bad

    def listening_point(self, distance: float):
        """(point, description): the default ear, `distance` in front of what radiates to the outside (B-041, the
        user 12.11.26): the plain average centre of every radiator that leaves the enclosure (a driver or passive
        radiator side facing the Exterior, a mouth, any other opening that is not a port end or a cap), along their mean
        outward normal (the largest radiator's when they face apart). Port ends only when nothing else radiates;
        (None, "") without a build. A wall between that point and every radiator moves it (B-106: ear_facing)."""
        if self.build is None:
            return None, ""
        b = self.build
        roles = self.definition.surface_roles()
        sided = {d.name for d in self.definition.of_kind("driver")} | \
            {d.name for d in self.definition.of_kind("passive_radiator")}
        rad, ports = [], []                              # (name, centre, outward normal, area)
        for d in list(self.definition.of_kind("driver")) + list(self.definition.of_kind("passive_radiator")):
            bd, c = b.drivers.get(d.name), b.surfaces.get(d.name)
            if not bd or c is None:
                continue
            sgn = 1 if c.get("method") == "faces" else d.params.get("front_sign", 1)
            n = np.asarray(c["normal"], float) * sgn
            if bd.get("front") == "Exterior":            # (an open baffle: its front only)
                rad.append((d.name, np.asarray(c["centre"], float), n, float(c["area"])))
            elif bd.get("rear") == "Exterior":
                rad.append((d.name, np.asarray(c.get("rear_centre", c["centre"]), float), -n, float(c["area"])))
        for n_, s_ in b.surfaces.items():                # a cap closes its opening: a wall, no radiator (B-200)
            if n_ in sided or "Exterior" not in (s_.get("plus"), s_.get("minus")) \
                    or roles.get(n_) in ("cap", "termination"):
                continue
            item = (n_, np.asarray(s_["centre"], float),
                    np.asarray(s_["normal"], float) * (1 if s_.get("plus") == "Exterior" else -1), float(s_["area"]))
            (ports if roles.get(n_) == "port end" else rad).append(item)
        use = rad or ports
        if not use:
            p = self.driver_axis_point(distance)
            return p, (f"{distance:g} m on the driver axis" if p is not None else "")
        c = np.mean([u[1] for u in use], axis=0)
        m = np.sum([u[2] / max(np.linalg.norm(u[2]), 1e-12) for u in use], axis=0)
        if np.linalg.norm(m) > 0.5 * len(use):
            m = m / np.linalg.norm(m)
        else:                                            # radiators facing apart: the largest one's direction
            m = max(use, key=lambda u: u[3])[2]
            m = m / max(np.linalg.norm(m), 1e-12)
        if len(use) == 1:
            n_ = use[0][0]
            where = (f"{distance:g} m on the driver axis" if n_ in sided else f"{distance:g} m in front of {n_}")
        else:
            where = f"{distance:g} m in front of the centre of {len(use)} radiators"   # (B-193: no names, the tree
            #                                                                       lists the radiators)
        from ..engine.definition import ear_facing
        disp = getattr(self.doc, "display", None) or {}  # B-106: a wall between the ear and every radiator
        tris = disp["points"][disp["triangles"]] if "triangles" in disp else None
        p, moved = ear_facing(c + m * distance, use, b.openings, tris, distance)
        if moved:
            where = f"{distance:g} m in front of {moved}"
        return p, where

    def driver_axis_point(self, distance: float):
        """Point on the first driver's axis, `distance` in front of its radiating surface (m), or None."""
        if self.build is None:
            return None
        for d in self.definition.of_kind("driver"):
            c = self.build.surfaces.get(d.name)
            if c is not None:
                return np.asarray(c["centre"]) + np.asarray(c["normal"]) * d.params.get("front_sign", 1) * distance
        return None

    # ---- selection -----------------------------------------------------------------------------
    def select_face(self, tag: int):
        if self.doc is None:
            return
        tag = int(tag)
        if tag >= 0 and list(self.view.selected) == [tag]:   # a second click on the selected face: deselect (VM5)
            tag = -1
        self.view.select_faces([tag] if tag >= 0 else [])
        face = self.doc.faces.get(tag)
        self.work.show_face(face)
        self.view.show_air([])                           # a surface click replaces what the tree had highlighted
        self.view.show_element([])
        if face is not None:
            self.tree.show_face(tag)
            self.st_sel.setText(f"Selection: face {tag}, {face.type.lower()}, {face.area * 1e4:.1f} cm²")
        else:
            self.tree.clearSelection()
            self.st_sel.setText("Selection: none")

    def _view_changed(self):
        if self.doc is not None and self.project is not None:
            self.dirty = True
            self._update_title()

    # ---- dialogs ------------------------------------------------------------------------------
    def _ask_import(self):
        if not self.confirm_discard("importing another model"):
            return
        # the portable build ships the example designs in "examples" next to SolidWaves.exe (a VM test build also
        # the test models in "models")
        here = Path(sys.executable).parent
        models = next((here / f for f in ("examples", "models") if (here / f).is_dir()), here / "examples")
        from .dialog_base import dialog_dir, remember_dir
        start = dialog_dir(self, "import_step", str(models) if getattr(sys, "frozen", False) and models.is_dir() else "")
        path, _ = QFileDialog.getOpenFileName(self, "Import STEP", start, "STEP files (*.step *.stp *.STEP *.STP)")
        remember_dir(self, "import_step", path)
        if path:
            self._guarded(f"Import {Path(path).name}", self.import_step, path)

    def _guarded(self, what, fn, *a):
        """A file command from a menu: a failure is logged and shown, not lost in the console."""
        try:
            return fn(*a)
        except Exception as ex:                          # noqa: BLE001 - reported to the user
            self.busy(None)
            self.work.message(f"{what} failed. {type(ex).__name__}: {ex}")
            if not getattr(self, "_no_prompt", False):
                QMessageBox.warning(self, what, f"{what} failed:\n{ex}")
            return None

    def _ask_open(self):
        if not self.confirm_discard("opening another project"):
            return
        from .dialog_base import dialog_dir, remember_dir
        path, _ = QFileDialog.getOpenFileName(
            self, "Open project", dialog_dir(self, "open_project"),
            f"{PROJECT_KIND} (*{PROJECT_SUFFIX});;Project folder of an earlier version (project.json)")
        remember_dir(self, "open_project", path)
        if path:
            self._guarded(f"Open {Path(path).name}", self.open_project, path)

    def _save(self):
        if self.project is None:
            self._ask_save_as()
        elif self.doc is not None:
            self._guarded("Save project", self.save_project)

    def _ask_save_as(self):
        if self.doc is None:
            return
        if self.project is not None:
            start = str(self.project.location.with_suffix(PROJECT_SUFFIX))
        else:                                            # the CAD export's name, not the healed copy's (B-111)
            start = self._unsaved_name() + PROJECT_SUFFIX
        path, _ = QFileDialog.getSaveFileName(self, "Save project as", start, f"{PROJECT_KIND} (*{PROJECT_SUFFIX})")
        if path:
            if not is_project_file(path):
                path += PROJECT_SUFFIX
            self._guarded(f"Save {Path(path).name}", self.save_project, path)

    # ---- the DSP signal chain (Crossover) ------------------------------------------------------------
    def ensure_signal(self):
        """The Crossover tab opened: a design with drivers and no chain gets one output per driver, no filters (the
        results do not change until a block is added)."""
        from ..engine import dsp
        ds = [d.name for d in self.definition.of_kind("driver")]
        if self.definition.signal or not ds:
            return
        self.definition.signal = dsp.direct(ds)
        self.dirty = True
        self.results.set_signal(self.definition.signal)
        self.work.message("Signal chain: one output per driver at the input level. 0 dB is the results' Drive, 2.83 V.")

    def show_signal_chain(self, on: bool = True):
        """The signal chain in the 3D Model pane (the view comes back with Elements, any element tool, or again)."""
        a = self.actions["signal_chain"]
        a.blockSignals(True)
        a.setChecked(bool(on))
        a.blockSignals(False)
        if not on:
            return self.show_3d()
        self.ensure_signal()
        if self.signal_editor is None:
            from .signal_editor import SignalEditor
            from .commands import SetSignal
            ed = SignalEditor()
            ed.changed.connect(lambda sig, text: self.undo.push(SetSignal(self, sig, text)))
            ed.edit_requested.connect(self.open_block_tool)
            ed.re_of = lambda: {d.name: (d.params.get("driver") or {}).get("Re")
                                for d in self.definition.of_kind("driver")}
            self.center_stack.addWidget(ed)
            self.signal_editor = ed
        shown = self.center_stack.currentWidget() is self.signal_editor
        self.signal_editor.load(self.definition.signal or {})
        self.center_stack.setCurrentWidget(self.signal_editor)
        self.panes["3D Model"].title_label.setText("Signal chain")
        if not shown:                                    # shown again: the view this project's chain had
            self._chain_view_follow()
        return self.signal_editor

    def _chain_view_key(self) -> str:
        return str(self.project.location) if getattr(self, "project", None) is not None else f"doc:{id(self.doc)}"

    def _chain_view_follow(self, leaving: bool = False, switched: bool = False):
        """The chain's view per project (VM 11.11, R15): fitted the first time a project's chain is shown, then
        kept as the user left it (zoom and place), also after Group / Ungroup and switching to the 3D view and back.
        leaving: the chain is hidden, its view stored; switched: another project while the chain is in view (the
        view the last one had stored)."""
        ed = self.signal_editor
        if ed is None:
            return
        views = self.__dict__.setdefault("_chain_views", {})
        old = getattr(ed, "_view_key", None)
        if old is not None and (leaving or switched):
            views[old] = ed.view_state()
        if leaving:
            return
        key = self._chain_view_key()
        st = views.get(key) or views.get(f"doc:{id(self.doc)}")   # (a new project saved: the view it had)
        ed._view_key = key
        from PySide6.QtCore import QTimer
        if st is None:                                   # the first show of this project's chain: fitted
            QTimer.singleShot(0, lambda: (ed.fit(), views.__setitem__(key, ed.view_state())))
        else:
            QTimer.singleShot(0, lambda: ed.set_view_state(st))

    def show_3d(self):
        if self.center_stack.currentWidget() is self.view:
            return
        if self.signal_editor is not None and self.center_stack.currentWidget() is self.signal_editor:
            self._chain_view_follow(leaving=True)
        self.center_stack.setCurrentWidget(self.view)
        self.panes["3D Model"].title_label.setText("3D Model")
        if "signal_chain" in self.actions:
            self.actions["signal_chain"].blockSignals(True)
            self.actions["signal_chain"].setChecked(False)
            self.actions["signal_chain"].blockSignals(False)

    def open_block_tool(self, nid: str):
        """A block, input or output of the chain in the docked tool pane; it previews live, OK is one undo step."""
        from .block_tools import BlockTool
        old = getattr(self, "element_dialog", None)
        try:
            if old is not None and old.isVisible():
                old.reject()
        except RuntimeError:
            pass
        try:
            dlg = BlockTool(self, nid)
        except KeyError:
            return None
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        orig = dlg.orig
        dlg.accepted.connect(lambda: self._commit_block(orig, dlg.sig, dlg.label()))
        dlg.rejected.connect(lambda: self.preview_signal(orig))
        self.dock_tool(dlg)
        self.element_dialog = dlg
        return dlg

    def _commit_block(self, orig, sig, text):
        from .commands import SetSignal
        import copy as _copy
        self.definition.signal = _copy.deepcopy(orig)    # the undo step goes from the chain before the tool
        if sig != orig:
            self.undo.push(SetSignal(self, sig, text))
        else:
            self.preview_signal(orig)

    def preview_signal(self, sig):
        """A chain shown live while a block tool is open: the definition holds it, the results follow (the drivers'
        solutions are kept), nothing is kept for Compare and no undo step is made until OK."""
        import copy as _copy
        self.definition.signal = _copy.deepcopy(sig)
        self.results.set_signal(self.definition.signal)
        if self.signal_editor is not None and self.center_stack.currentWidget() is self.signal_editor:
            self.signal_editor.load(self.definition.signal)
        self.follow_chain()

    # ---- B-219: the shown analysis through the current signal chain, no solve ----------------------------------
    def _shown_chain(self):
        """The signal chain the shown result was weighted with: the result's own, else its definition's."""
        r = self.results.result
        if r is None:
            return None
        if hasattr(r, "signal"):
            return r.signal
        rd = self.results.meta.get("definition") or getattr(self, "_result_definition", None)
        return rd.signal if rd is not None else None

    def _units_of_shown(self):
        """Each driver's own solution of the shown result (kept with it since 28.11), else from the window's model
        when that model is the shown result's and fits the definition; None when neither is there."""
        r = self.results.result
        u = getattr(r, "units", None) if r is not None else None
        if u is not None:
            return u
        m = getattr(self, "tier1_model", None)
        if m is None or r is not getattr(self, "tier1_result", None) or self._stale_reason() \
                or geometry_key(self.definition, self._model_settings()) != self.tier1_key:
            return None
        try:
            return self._units(m, self._ears())
        except Exception:                                # noqa: BLE001 - then the result stays as it is
            return None

    def follow_chain(self) -> bool:
        """A signal chain edit (a block, a value, wiring, bypass; a block tool's live preview): the shown analysis
        is weighted again from each driver's own solution, with no solve and no new analysis row. SPL, impedance,
        excursion and the amplifier loads follow the chain. Its row keeps the new curves, and the result is not out
        of date for it. A move of blocks on the canvas changes no curve. False when the shown result holds no
        per-driver solutions (saved before 28.11 without its model): Run updates it then."""
        import copy as _copy
        from ..engine import dsp
        res = self.results
        r = res.result
        if r is None:
            return False
        sig = self.definition.signal
        rd = getattr(self, "_result_definition", None)
        if dsp.same_chain(self._shown_chain(), sig):
            if rd is not None and rd.signal != sig:      # (a layout change only: the definitions still match)
                rd.signal = _copy.deepcopy(sig)
            if res.meta.pop("stale_chain", None):        # the chain set back: as it was
                res.set_result(r, {k: v for k, v in res.meta.items() if k not in ("stale", "stale_text")},
                               keep_view=True)
                self._t2_mark_stale()
            return True
        units = self._units_of_shown()
        if units is None:                                # no per-driver solutions kept: Run updates it
            if not res.meta.get("stale"):
                res.set_stale(self.STALE, "The signal chain changed since these results. Run to update them.")
                res.meta["stale_chain"] = True
            return False
        from ..engine.tier1 import solve_signal
        new = solve_signal(None, self.definition, None, units)
        if len(units.drivers) == 1 and not self.definition.dsp_active() and not new.outputs:
            new.drivers = {}                             # one driver, no chain: no per-driver curve (as a run)
        new.units = units
        new.signal = _copy.deepcopy(sig)
        d = (res.meta.get("definition") or rd or self.definition).copy()
        d.signal = _copy.deepcopy(sig)
        for k in res.kept:
            if k["result"] is r:                         # the same row: its curves through the new chain
                k["result"] = new
                k["meta"]["definition"] = d.copy()
        meta = dict(res.meta, definition=d)
        stale = meta.get("stale")
        self.analyses._showing = True
        try:
            res.set_result(new, meta, keep_view=True)
        finally:
            self.analyses._showing = False
        if stale:
            res._stale_line()
        if getattr(self, "tier1_result", None) is r:
            self.tier1_result = new
        if rd is not None:
            self._result_definition = rd.copy()
            self._result_definition.signal = _copy.deepcopy(sig)
        if not stale:
            self._t2_mark_stale()                        # "Up to date" stays (B-194)
        fv = getattr(self, "field", None)
        if fv is not None:
            fv.result_changed()
        return True

    def crossover_preset(self, ways: int):
        """2-way / 3-way: which driver plays which band, frequencies, family and slope (a settings box)."""
        from .dsp_dialogs import PresetDialog
        if not self.definition.of_kind("driver"):
            self._inform("Crossover", "Define the drivers first.")
            return None
        dlg = PresetDialog(self, ways)
        dlg.accepted.connect(lambda: self._apply_preset(dlg))
        if not getattr(self, "_no_prompt", False):
            dlg.open()
        self.preset_dialog = dlg
        return dlg

    def _apply_preset(self, dlg):
        from .commands import SetSignal
        sig = dlg.signal()
        if sig is not None:
            self.undo.push(SetSignal(self, sig, dlg.label()))

    def dsp_settings(self):
        from .dsp_dialogs import DspSettingsDialog
        self.ensure_signal()
        if not self.definition.signal:
            self._inform("DSP settings", "Define the drivers first.")
            return None
        dlg = DspSettingsDialog(self, self.definition.signal)
        dlg.accepted.connect(lambda: self._apply_dsp_settings(dlg))
        if not getattr(self, "_no_prompt", False):
            dlg.open()
        self.dsp_dialog = dlg
        return dlg

    def _apply_dsp_settings(self, dlg):
        from .commands import SetSignal
        sig = dict(self.definition.signal, **dlg.values())
        self.undo.push(SetSignal(self, sig, "DSP settings"))

    def dsp_bypass(self, on: bool):
        from .commands import SetSignal
        self.ensure_signal()
        if not self.definition.signal:
            return
        self.undo.push(SetSignal(self, dict(self.definition.signal, bypass=bool(on)), "Bypass DSP" if on else "DSP on"))

    def dsp_export(self, path=None, fmt: str | None = None):
        """Crossover > Export DSP: the chain's biquads at the sample rate, per output (miniDSP style, or an Equalizer
        APO config by the file type chosen)."""
        from ..engine import dsp
        self.ensure_signal()
        sig = self.definition.signal
        if not sig:
            self._inform("Export DSP", "Define the drivers first.")
            return None
        if path is None:
            path, flt = QFileDialog.getSaveFileName(
                self, "Export DSP", "crossover.txt", "Biquads, miniDSP style (*.txt);;Equalizer APO config (*.txt)")
            if not path:
                return None
            fmt = "apo" if "APO" in flt else "biquads"
        if sig.get("mode") == "analog":
            self.work.message("Export DSP: the chain is set to analog. The biquads are its digital form at "
                              f"{float(sig.get('fs', 48000)) / 1000:g} kHz.")
        text = dsp.export_text(sig, fmt or "biquads")
        Path(path).write_text(text, encoding="utf-8")
        bad = [o for o, s in dsp.output_sections(sig).items() if "error" in s]
        from .panes import count
        self.work.message(f"Export DSP: {path}" + (f". Not exported: {count(len(bad), 'output')} fed by several "
                                                     "paths." if bad else ""))
        return Path(path)

    def export_results(self, *_):
        stem = self.project.name if getattr(self, "project", None) else (self.doc.path.stem if self.doc else "result")
        return self.results.export_dialog(stem)

    def _ask_screenshot(self):
        """Results > Image: a small dialog first, the 3D view alone or with a result plot underneath (the plots with
        data, the last choice of the session preselected), then the file dialog. With no plot drawn, the file dialog
        at once."""
        from PySide6.QtWidgets import QComboBox, QDialogButtonBox, QFormLayout
        from .dialog_base import place
        names = self.results.image_plots()
        if not names:
            return self._save_image_as(None)
        dlg = QDialog(self)
        dlg.setWindowTitle("Save image")
        form = QFormLayout(dlg)
        dlg.plot = QComboBox()
        dlg.plot.addItems(["None", *names])
        last = getattr(self, "_image_plot", "None")
        dlg.plot.setCurrentText(last if last in names else "None")
        dlg.plot.setToolTip("The plot is saved under the 3D view at the same width.")
        form.addRow("Plot underneath", dlg.plot)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Save...")
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        place(dlg, "save_image")

        def chosen():
            self._image_plot = dlg.plot.currentText()   # remembered for the session
            self._save_image_as(None if self._image_plot == "None" else self._image_plot)
        dlg.accepted.connect(chosen)
        dlg.open()
        return dlg

    def _save_image_as(self, plot):
        """The 3D view as a PNG, its key, frequency and drive drawn in (V15). plot: that result plot underneath, at
        the view's width, as shown in the Results pane."""
        path, _ = QFileDialog.getSaveFileName(self, "Save image", "view.png", "PNG image (*.png)")
        if not path:
            return None
        if plot is None:
            self.view.save_image(path, key=True)
            return Path(path)
        import tempfile
        from PySide6.QtGui import QColor, QImage, QPainter
        with tempfile.TemporaryDirectory() as tmp:
            self.view.save_image(Path(tmp) / "view.png", key=True)
            top = QImage(str(Path(tmp) / "view.png")).convertToFormat(QImage.Format_RGB32)
        dpr = top.width() / max(self.view.vtk.width(), 1)
        low = self.results.plots[plot].image(top.width(), dpr, self.results.image_aspect(plot))
        img = QImage(top.width(), top.height() + low.height(), QImage.Format_RGB32)
        img.fill(QColor(theme.PLOT_BG))
        p = QPainter(img)
        p.drawImage(0, 0, top)
        p.drawImage(0, top.height(), low)
        p.end()
        if not img.save(path, "PNG"):
            self.work.message(f"Image not saved. Cannot write {path}.")
            return None
        return Path(path)

    def screenshot(self, path) -> None:
        """Whole window including the 3D view, saved as PNG (used for test reports and documentation)."""
        from PySide6.QtGui import QPainter
        QApplication.processEvents()
        pm = self.grab()
        vtkw = self.view.vtk
        p = QPainter(pm)
        if vtkw.isVisible():                             # a maximised other pane: no 3D view in the image
            pos = vtkw.mapTo(self, vtkw.rect().topLeft())
            p.drawImage(pos, self.view.to_qimage().scaled(vtkw.width(), vtkw.height()))
        for w in self.view.overlays if vtkw.isVisible() else []:   # the floating toolbars on top of the 3D view
            if w.isVisible():
                p.drawPixmap(w.mapTo(self, w.rect().topLeft()), w.grab())
        p.end()
        pm.save(str(path))

    def _about(self):
        QMessageBox.about(self, "About SolidWaves", f"<b>SolidWaves</b> {version_text()}<br>"
                          "Loudspeaker enclosure simulation from CAD models.<br>GPL-3.0-or-later.<br><br>"
                          f"3D view: {self._gl_text or gl.MODE}")

    def report_opengl(self):
        """Log which OpenGL the 3D view runs on; explain when there is none."""
        if gl.MODE == "unavailable":
            QMessageBox.warning(self, "No OpenGL 3.2", "The 3D view needs OpenGL 3.2 or later. This computer does "
                                "not provide it.<br><br>In a virtual machine, enable 3D acceleration. Or use the "
                                "portable build, which falls back to software rendering.")
            return
        try:
            self.view.vtk.GetRenderWindow().Render()
            name = gl.renderer(self.view.vtk.GetRenderWindow())
        except Exception:                                # noqa: BLE001 - information only
            name = ""
        self._gl_text = ("software rendering, " if gl.MODE == "software" else "") + (name or "OpenGL")
        self.work.message(f"3D view: {self._gl_text}")
        gl._note(f"3D view: {self._gl_text}")
        if gl.MODE == "software":
            self.st_main.setText("Ready · software rendering")

    def _unsaved_name(self) -> str:
        """The name of a model not saved yet: the CAD export's, not the healed copy's (B-111, B-146)."""
        if self.doc is None:
            return ""
        return Path(getattr(self, "source_step", None) or self.doc.path).stem

    def _update_title(self):
        """'Ported_Box* · SolidWaves 0.1 beta · test-a1b2c3d': the project's name, '*' while it has unsaved changes or
        was never saved, the version and the build ("dev" from source; the user, 7.12). Before the first save: the name
        Save as proposes (B-146: not 'FINAL_healed')."""
        name = self.project.name if self.project else self._unsaved_name()
        star = "*" if self.dirty or (self.doc is not None and self.project is None) else ""
        app = f"SolidWaves {version_text()}"
        self.setWindowTitle(f"{name}{star} · {app}" if name else app)

    def closeEvent(self, ev):
        if not self.confirm_discard("closing"):
            ev.ignore()
            return
        self.stop_analysis()                             # the Tier 1 process (and its workers) end with the window
        self.analyses.stop()
        self.trial_cancel()
        self._keep_window_state()
        ev.accept()
