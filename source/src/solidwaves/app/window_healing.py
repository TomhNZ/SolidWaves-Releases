"""Assembly healing in the main window: the check after an import (several bodies), the Healing dialog when the bodies
have open joints (held while another tool is open), Heal assembly... on the geometry file's row, the healing job, the
healed solid swapped in, the tree's Healing node and its marks in the 3D view, the settings kept in the project and
applied again to each new export (Replace geometry, Watch the STEP file).
A mixin of MainWindow (main_window.py); the work is engine.healing's, in a worker process (app.jobs)."""
from __future__ import annotations

import shutil
from pathlib import Path

from PySide6.QtCore import Qt
from . import errors

SOURCE_DIR = "geometry/source"                   # the assembly STEP inside a project (the healed solid is its geometry)
HELD_TEXT = "Assembly with open joints: Heal assembly..."   # the status bar while the dialog waits for a tool
WAIT_ANSWER_TEXT = "waiting for healing: OK or Cancel"   # workflow stage 2 while the dialog waits for the user


def _compact(rep: dict) -> dict:
    """A heal report as the project keeps it: no machine paths."""
    return {k: v for k, v in rep.items() if k not in ("path", "source", "cached")}


def heal_summary(rep: dict) -> str:
    """'8 joints glued, 3 holes and 4 frame screw holes filled, 1 left open, 0 bodies left out'."""
    n_out = sum(1 for x in rep.get("left_out", []) if x.get("body") is not None)
    n_open = len(rep.get("open", [])) + len(rep.get("holes_open", []))
    g = len(rep.get("glued", []))
    fr = sum(1 for h in rep.get("holes_filled", []) if h.get("frame"))
    f = len(rep.get("holes_filled", [])) - fr
    holes = f"{f} hole{'s' if f != 1 else ''}" + (f" and {fr} frame screw hole{'s' if fr != 1 else ''}" if fr else "")
    return (f"{g} joint{'s' if g != 1 else ''} glued, {holes} filled, {n_open} left open, "
            f"{n_out} bod{'y' if n_out == 1 else 'ies'} left out")


class HealingMixin:
    healing = None          # dict(assembly=Path, settings=dict, report=dict, bodies=[check rows left out], check=dict)
    heal_job_ = None
    _heal_pending = None    # (report, assembly, doc): a dialog waiting for the open tool to close

    # ---- the check -------------------------------------------------------------------------------------------
    def _heal_after_import(self, path):
        """After an import: an assembly (several bodies) is checked in the background; open joints between its
        bodies open the Healing dialog. One body, or bodies that touch everywhere: nothing more."""
        if self.doc is None or getattr(self.doc, "parts", 1) < 2:
            return None
        doc = self.doc
        return self._heal_check(path, lambda rep: self._heal_checked(path, rep, doc))

    def heal_assembly(self):
        """The geometry file's row > Heal assembly...: a model of several bodies with no healing (Cancel at import, a
        Replace or Watch of an assembly) checked in the background, then the Healing dialog, open joints or not."""
        if self.doc is None or getattr(self.doc, "parts", 1) < 2 or self.healing:
            return None
        doc, path = self.doc, Path(self.doc.path)
        return self._heal_check(path, lambda rep: self._heal_checked(path, rep, doc, asked=True))

    def _heal_check(self, path, done):
        """engine.healing.check of `path`: done(report) at once when it is known, else from a worker with progress."""
        from ..engine.healing import cached_check
        self._heal_cancel()
        try:
            rep = cached_check(path)
        except OSError:
            rep = None
        if rep is not None:
            done(rep)
            return None
        from .jobs import heal_check_job
        job = heal_check_job(path, parent=self)
        self.heal_job_ = job
        job.progress.connect(self._heal_progress)
        job.finished.connect(lambda rep: (self._heal_job_end(job), done(rep)))
        job.failed.connect(lambda t: (self._heal_job_end(job), self.work.message(errors.failed("Assembly check", t)),
                                      self.status_ready(), self._ensure_build_later()))
        self.busy("Checking the assembly")
        self.st_main.setText("Checking the assembly")
        job.start()
        return job

    def _heal_checked(self, path, rep, doc, asked=False):
        """A check finished for the model `doc`: the dialog when the bodies have open joints (or the user asked)."""
        from ..engine.healing import needs_healing
        if self.doc is None or self.doc is not doc:
            return                                       # another model since
        if not needs_healing(rep):
            self.work.message(f"Assembly check: {rep['summary']}")   # the summary says "no open joints"
            if not asked:
                if self.st_main.text().startswith("Checking the assembly"):
                    self.st_main.setText("Ready")
                self._ensure_build_later()               # nothing to heal: the model as imported is built now
                return
        else:
            self.work.message(f"Assembly check: {rep['summary']}")
        self._heal_offer(rep, path, doc, centre=not asked)

    # ---- the dialog held while another tool is open ---------------------------------------------------------------
    def _heal_offer(self, rep, path, doc, centre=True):
        """The dialog for a finished check: at once, or, while another tool is open in the side pane or the centre
        shows another page than the model, held (opening it would close that tool) with the status bar saying so;
        it opens when the tool closes and the model is shown again. centre False: the centre page does not hold it
        (the user asked for it from the tree)."""
        if getattr(self, "_build_pending", None) is doc:  # the check is in: the build waits for the user's answer
            self.work.set_stage(1, None, WAIT_ANSWER_TEXT)
        if self._heal_tool_open(centre):
            self._heal_pending = (rep, path, doc)
            self.st_main.setText(HELD_TEXT)
            return None
        self._heal_pending = None
        self.status_ready()
        return self.open_healing(rep, path)

    def _heal_tool_open(self, centre=True) -> bool:
        """Another tool than the Healing dialog in the side pane, or (centre) another page than the 3D model in the
        centre."""
        from .healing_dialog import HealingDialog
        host, side = getattr(self, "tool_host", None), getattr(self, "side_stack", None)
        if host is not None and side is not None and side.currentWidget() is host:
            dlg = host.scroll.widget()
            if dlg is not None and not isinstance(dlg, HealingDialog):
                return True
        stack = getattr(self, "center_stack", None)
        return bool(centre) and stack is not None and stack.currentWidget() is not self.view

    def _heal_release_later(self, *_):
        """A tool closed or the centre page changed: a held dialog looked at once the event is done."""
        if self._heal_pending is not None:
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0, self._heal_release)

    def _heal_release(self):
        p = self._heal_pending
        if p is None:
            return
        rep, path, doc = p
        if self.doc is not doc:                          # another model since: the dialog was for the one before
            self._heal_drop()
            return
        if self._heal_tool_open():                       # the next tool opened: still held
            self.st_main.setText(HELD_TEXT)
            return
        self._heal_pending = None
        self.status_ready()
        self.open_healing(rep, path)

    def _heal_drop(self):
        """A held dialog dropped (a new model, a new geometry swapped in)."""
        self._heal_pending = None
        if self.st_main.text() == HELD_TEXT:
            self.st_main.setText("Ready")

    def _heal_progress(self, text):
        self.st_main.setText(text)
        self.busy(text)
        dlg = self._heal_dialog()
        if dlg is not None and dlg.running:
            dlg.set_progress(text)

    def _heal_job_end(self, job):
        if self.heal_job_ is job:
            self.heal_job_ = None
        others = [getattr(self, k, None) for k in ("tier1_job", "paths_job_", "compare_job_")]
        if not any(j is not None and not j.done for j in others):
            self.busy(None)

    def _heal_cancel(self):
        """Stop a running check or healing (Stop, a new model); the dialog stays open, ready again."""
        job = self.heal_job_
        stopped = job is not None and not job.done
        if stopped:
            job.cancel()
        self.heal_job_ = None
        dlg = self._heal_dialog()
        if dlg is not None and dlg.running:
            dlg.set_running(False)
            self.work.message("Healing: stopped")
        elif stopped:                                    # an assembly check
            self.st_main.setText("Assembly check stopped")
            if self.doc is not None and getattr(self, "_build_pending", None) is self.doc:
                self.work.message("Assembly check stopped. The bodies are built as imported. To check them again, "
                                  "right-click the geometry file's row > Heal assembly...")
                self.work.set_stage(1, None, "assembly check stopped: building the bodies as imported")
                self._ensure_build_later()               # after an import no healing answer will come: built now
            else:
                self.work.message("Assembly check stopped.")

    def _heal_dialog(self):
        dlg = getattr(self, "healing_dialog", None)
        try:
            return dlg if dlg is not None and dlg.isVisible() else None
        except RuntimeError:                             # closed (deleted with the tool)
            self.healing_dialog = None
            return None

    def _heal_close_dialog(self, note=None):
        """Close the dialog (a new model, a new geometry swapped in: it was for the assembly before), or drop it when
        held; `note` logged in place of the Cancel message."""
        self._heal_drop()
        dlg = self._heal_dialog()
        if dlg is not None:
            self._heal_note = note
            try:
                dlg.reject()
            finally:
                self._heal_note = None

    # ---- the dialog --------------------------------------------------------------------------------------------
    def open_healing(self, report=None, assembly=None, settings=None):
        """The Healing dialog for `report` (engine.healing.check of `assembly`). Without a report (the tree's Healing
        settings...): the healed model's assembly is checked again and the dialog opens with its settings."""
        from ..engine.healing import HealSettings
        from .healing_dialog import HealingDialog
        if report is None:
            h = self.healing
            if not h:
                return None
            a = h.get("assembly")
            if a is None or not Path(a).exists():
                self._inform("Healing settings", "The assembly STEP is not in the project. Import it again to heal it.")
                return None
            s = HealSettings.from_dict(h.get("settings"))
            if h.get("check"):
                return self.open_healing(h["check"], a, s)
            self._heal_check(a, lambda rep: self.open_healing(rep, a, s))
            return None
        if self.doc is None:
            return None
        self.show_3d()
        old = getattr(self, "element_dialog", None)      # one tool at a time in the side pane
        try:
            if old is not None and old.isVisible():
                old.reject()
        except RuntimeError:
            pass
        self.view.show_air([])
        self.view.show_element([])
        dlg = HealingDialog(self, report, settings, assembly)
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.healRequested.connect(lambda s, dlg=dlg: self._heal_start(dlg, s))
        dlg.rejected.connect(lambda: self._heal_rejected())
        dlg.finished.connect(lambda _: self.status_ready())
        self.dock_tool(dlg)
        self.healing_dialog = self.element_dialog = dlg
        return dlg

    def _heal_rejected(self):
        job = self.heal_job_
        if job is not None and not job.done:
            job.cancel()
            self.heal_job_ = None
            self._heal_job_end(None)
        self.work.message(getattr(self, "_heal_note", None) or "Healing cancelled. The model is unchanged.")
        self._ensure_build_later()                       # the assembly kept as imported: built now

    def _heal_start(self, dlg, settings):
        from .jobs import heal_job
        job = self.heal_job_
        if job is not None and not job.done:
            job.cancel()
        job = heal_job(dlg.assembly, settings, parent=self)
        self.heal_job_ = job
        job.progress.connect(self._heal_progress)
        job.finished.connect(lambda res: (self._heal_job_end(job), self._healed(dlg, settings, *res)))
        job.failed.connect(lambda t: (self._heal_job_end(job), self._heal_failed(dlg, t)))
        self.busy("Healing the assembly")
        job.start()
        return job

    def _heal_failed(self, dlg, text):
        self.work.message(errors.failed("Healing", text))
        self.status_ready()                              # not "Healing: gluing ..." any more (VM 08.11 P14)
        try:
            dlg.set_error(text)
        except RuntimeError:
            pass

    def _healed(self, dlg, settings, path, rep):
        """The healed solid is written: it replaces the model (one undo step; with elements defined, through the
        Review box as Replace geometry does)."""
        try:
            assembly, check, bodies = dlg.assembly, dlg.report, dlg.bodies
        except RuntimeError:                             # the dialog went (Cancel at the last moment)
            return
        h = self.healing
        if not (h and h.get("assembly") is not None and Path(h["assembly"]) == Path(assembly)):
            assembly = self._private_copy(assembly)      # a copy that a new export cannot change
        found = {x["body"] for x in rep.get("left_out", []) if x.get("body") is not None}
        healing = dict(assembly=Path(assembly), settings=settings.to_dict(), report=_compact(rep),
                       bodies=[b for b in bodies if b["body"] in found], check=check)
        copy = self._healed_copy(path, assembly)
        self.work.message(f"Healed {Path(assembly).name} in {rep.get('seconds', 0):g} s. {heal_summary(rep)}, "
                          f"{rep.get('solids', '?')} solid{'s' if rep.get('solids') != 1 else ''}.")
        for n in rep.get("notes", []):
            self.work.message(f"Healing: {n}")
        try:
            dlg.close_accepted()
        except RuntimeError:
            pass
        self._apply_healed(copy, healing)

    def _healed_copy(self, path, assembly) -> Path:
        """The healed STEP from the cache as '<assembly>_healed.step' in the session's work folder."""
        from ..project import _work_dir
        dest = _work_dir() / "geometry" / f"{Path(assembly).stem}_healed.step"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        return dest

    def _apply_healed(self, path, healing, source=None):
        """Swap the healed solid in with its healing record: at once when nothing is defined yet, else after the
        Review box (the definition matched onto it)."""
        from .commands import ReplaceGeometry
        src = source or getattr(self, "source_step", None)
        if not self.definition.elements:
            self.undo.push(ReplaceGeometry(self, path, self.definition, source=src, healing=healing,
                                           text=f"Heal {Path(src or path).name}"))
            return None
        return self._replace_review(path, source=src, healing=healing)

    # ---- Replace geometry / Watch the STEP file with healing ----------------------------------------------------
    def _heal_replace(self, path):
        """A new export of a healed assembly: the same healing first (background), then the Review box."""
        from ..engine.healing import HealSettings, same_body
        from .jobs import heal_job
        h = self.healing
        s = HealSettings.from_dict(h.get("settings"))
        src = Path(path)
        assembly = self._private_copy(src)
        self.work.message(f"{src.name}: healing as before, joints up to {s.glue_max:g} mm, holes up to Ø{s.hole_max:g} mm, "
                          f"{len(s.leave_out)} bod{'y' if len(s.leave_out) == 1 else 'ies'} left out"
                          + (", through-holes filled too" if s.fill_through else ""))
        self._heal_cancel()
        job = heal_job(assembly, s, parent=self)
        self.heal_job_ = job

        def done(res):
            self._heal_job_end(job)
            out, rep = res
            lost = [x for x in rep.get("left_out", []) if x.get("body") is None]
            if lost:
                self.work.message(f"Healing: {len(lost)} bod{'y' if len(lost) == 1 else 'ies'} to leave out not found "
                                  f"in {src.name}. {'It stays' if len(lost) == 1 else 'They stay'} in the model.")
            rows = [b for b in (h.get("bodies") or []) for x in rep.get("left_out", [])
                    if x.get("body") is not None and same_body(x["fingerprint"], b)]
            healing = dict(assembly=assembly, settings=s.to_dict(), report=_compact(rep), bodies=rows)
            self.work.message(f"Healed {src.name}: {heal_summary(rep)}")
            self._replace_review(self._healed_copy(out, src), source=src, healing=healing)
        job.progress.connect(self._heal_progress)
        job.finished.connect(done)
        job.failed.connect(lambda t: (self._heal_job_end(job), self.work.message(errors.failed("Healing", t)),
                                      self.status_ready(),
                                      self._inform("Replace geometry", f"{src.name} could not be healed: {t}")))
        self.busy("Healing the new export")
        job.start()
        return job

    # ---- the tree's Healing node --------------------------------------------------------------------------------
    def healing_row_selected(self, cat: str, idx: int):
        """A row of the Healing node: what it lists, marked in the 3D view (a body left out as its box)."""
        from .healing_dialog import (
            FILL,
            GLUE,
            GONE,
            OPEN,
            body_box,
            hole_mesh,
            joint_mesh,
            visible_size,
        )
        h = self.healing
        if not h or not cat or self.doc is None:
            self.view.show_heal([])
            return
        rep, vis = h.get("report", {}), visible_size(self.doc)
        groups = dict(glued=[(joint_mesh(j, vis), GLUE, 0.9) for j in rep.get("glued", [])],
                      filled=[(hole_mesh(x, vis), FILL, 0.9) for x in rep.get("holes_filled", [])],
                      left_out=[(body_box(b), GONE, 0.4) for b in h.get("bodies", [])],
                      open=[(joint_mesh(j, vis), OPEN, 0.9) for j in rep.get("open", [])]
                      + [(hole_mesh(x, vis), OPEN, 0.9) for x in rep.get("holes_open", [])])
        if cat == "all":
            items = [x for g in groups.values() for x in g]
        else:
            items = groups.get(cat, [])
            if 0 <= idx < len(items):
                items = [items[idx]]
        self.view.show_heal(items)

    # ---- the project ---------------------------------------------------------------------------------------------
    def _healing_to_project(self) -> dict | None:
        """The healing record for project.json; the assembly STEP copied into geometry/source/."""
        h = self.healing
        if not h or self.project is None:
            return None
        rel = None
        a = h.get("assembly")
        if a is not None and Path(a).exists():
            dest = self.project.folder / SOURCE_DIR / Path(a).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if Path(a).resolve() != dest.resolve():
                shutil.copy2(a, dest)
            rel = f"{SOURCE_DIR}/{dest.name}"
        return dict(assembly=rel, settings=h.get("settings", {}), report=h.get("report", {}), bodies=h.get("bodies", []))

    def _healing_from_project(self, p) -> dict | None:
        d = (p.settings or {}).get("healing")
        if not d:
            return None
        a = p.folder / d["assembly"] if d.get("assembly") else None
        if a is not None and a.exists():
            a = self._private_copy(a)                    # saving may overwrite geometry/source/: undo keeps this one
        else:
            a = None
        return dict(assembly=a, settings=d.get("settings", {}), report=d.get("report", {}), bodies=d.get("bodies", []))
