"""Faceted surfaces in the main window (B-208, B-209): after an import, curved or traced panels that arrive as
hundreds of thin flat strips are found in the background and the Faceted surfaces dialog offers to merge them. The
geometry file's row has Simplify faceted surfaces... for a project made before. The simplified solid replaces the
model as Replace geometry does, one undo step, the definition matched onto it.

How a project keeps it: the simplified STEP is the project's geometry (geometry/<name>_simplified.step). The STEP as
imported is copied to geometry/source/ and settings["facets"] holds the tolerance, the report and that copy's path.
The CAD file on disk is never changed. Replace geometry and Watch the STEP file simplify each new export the same way
before it is matched.
A mixin of MainWindow (main_window.py); the work is engine.facets', in a worker process (app.jobs)."""
from __future__ import annotations

import shutil
from pathlib import Path

from PySide6.QtCore import Qt
from . import errors

SOURCE_DIR = "geometry/source"                   # the STEP as imported, inside a project
MIN_CHECK_FACES = 60             # a model with fewer faces has no faceted panels worth a check


def _compact(rep: dict) -> dict:
    return {k: v for k, v in rep.items() if k not in ("cached",)}


def done_text(rep: dict, seconds: float) -> str:
    """'Faceted surfaces simplified at 1 mm in 2.1 s. Faces: 955 to 168. Air volume: -0.17 L.'"""
    dv = -float(rep.get("volume_change", 0.0))           # the solid grows: the air shrinks
    return (f"Faceted surfaces simplified at {float(rep['tol']):g} mm in {seconds:.1f} s. "
            f"Faces: {int(rep['faces'])} to {int(rep['faces_after'])}. Air volume: {dv:+.3f} L.")


class FacetsMixin:
    facets = None           # dict(tol=mm, report=dict, original=Path of the STEP as imported) once simplified
    facets_job_ = None
    facets_dialog = None
    quality = None          # engine.quality.grade of the model, for the Model quality row and the results

    # ---- the check -------------------------------------------------------------------------------------------
    def _facets_after_import(self, path):
        """After an import of one body: the check in the background; faceted panels open the dialog."""
        if self.doc is None or getattr(self.doc, "parts", 1) > 1 or self.doc.n_faces < MIN_CHECK_FACES:
            return None
        doc = self.doc
        return self._facets_check(path, lambda reps: self._facets_found(path, doc, reps, offer=True))

    def _facets_after_open(self):
        """After a project opens: faceted panels not simplified get one Log line with the way to simplify."""
        if self.doc is None or self.facets or getattr(self.doc, "parts", 1) > 1 or self.doc.n_faces < MIN_CHECK_FACES:
            return None
        doc, path = self.doc, Path(self.doc.path)
        return self._facets_check(path, lambda reps: self._facets_found(path, doc, reps, offer=False))

    def simplify_facets(self):
        """The geometry file's row > Simplify faceted surfaces...: the check, then the dialog."""
        if self.doc is None:
            return None
        if self.facets:
            self._inform("Faceted surfaces", f"Simplified at {float(self.facets['tol']):g} mm already.")
            return None
        doc, path = self.doc, Path(self.doc.path)
        return self._facets_check(path, lambda reps: self._facets_found(path, doc, reps, offer=True, asked=True))

    def _facets_check(self, path, done):
        from ..engine.facets import cached_find
        from .jobs import facets_find_job
        self._facets_cancel()
        try:
            reps = cached_find(path)
        except OSError:
            reps = None
        if reps is not None:
            done(reps)
            return None
        job = facets_find_job(path, parent=self)
        self.facets_job_ = job
        job.finished.connect(lambda reps: (self._facets_check_end(job), done(reps)))
        job.failed.connect(lambda t: (self._facets_check_end(job), self.work.message(errors.failed("Faceted surface check", t)),
                                      self._strips_failed(path)))
        job.start()
        return job

    def _facets_found(self, path, doc, reps, offer: bool, asked: bool = False):
        from ..engine.facets import TOL_DEFAULT, worth
        if self.doc is None or self.doc is not doc:
            return None                                  # another model since
        reps = {float(k): v for k, v in reps.items()}
        rep = reps.get(float(TOL_DEFAULT))
        self.tree.facets_offer = bool(worth(rep)) and not self.facets
        doc.quality_strips = int((rep or {}).get("faces_merged", 0))
        self.quality_refresh()                           # the strips counted: the Model quality row and its Log line
        if not worth(rep):
            if asked:
                self._inform("Faceted surfaces", "No faceted panels found.")
            return None
        if not offer or self._facets_tool_open():
            return None
        return self.open_facets(reps, path)

    # ---- the model quality (block K) ---------------------------------------------------------------------------
    def _strips_failed(self, path):
        """The faceted-surface check failed: the Model quality row and its Log line without the strips."""
        doc = self.doc
        if doc is not None and Path(doc.path) == Path(path) and getattr(doc, "quality_strips", None) is None:
            doc.quality_strips = -1
            self.quality_refresh()

    def _strips_checked(self, doc) -> bool:
        """The faceted-surface check applies: one body of MIN_CHECK_FACES faces or more, not simplified."""
        return getattr(doc, "parts", 1) <= 1 and doc.n_faces >= MIN_CHECK_FACES and not self.facets

    def quality_refresh(self, redraw: bool = True):
        """The Model quality row (engine.quality) from the model, its build and the faceted-surface check. Its Log
        line once per model, once the strips are counted. The tree is drawn again when the row changes."""
        from ..engine import quality as Q
        doc = self.doc
        if doc is None:
            self.quality = None
            return None
        strips = getattr(doc, "quality_strips", None)   # the strips counted for this model; -1: the check failed
        pending = strips is None and self._strips_checked(doc)
        if pending:
            from ..engine.facets import TOL_DEFAULT, cached_find
            try:
                reps = cached_find(Path(doc.path))
            except OSError:
                reps = None
            if reps is not None:
                rep = {float(k): v for k, v in reps.items()}.get(float(TOL_DEFAULT)) or {}
                strips = doc.quality_strips = int(rep.get("faces_merged", 0))
                pending = False
            elif self.facets_job_ is None:               # no check running for it: one in the background
                self._facets_check(Path(doc.path), lambda reps, doc=doc: self._facets_found(
                    Path(doc.path), doc, reps, offer=False))
        build = self.__dict__.get("_build_res")
        q = Q.grade(Q.measure(doc, build, strips if strips is None or strips >= 0 else None))
        q["pending"] = pending or build is None
        old = getattr(self, "quality", None)
        self.quality = q
        if q["log"] and not q["pending"]:
            said = getattr(self, "_logged_model_checks", set())
            if q["log"] not in said:
                self.work.message(q["log"])
                self._logged_model_checks = said | {q["log"]}
        if self.tree.quality != q:
            self.tree.quality = q
            if redraw and old is not None and (old.get("text"), old.get("tip")) != (q.get("text"), q.get("tip")):
                self._refresh()
        return q

    def quality_note(self) -> str:
        """The results' note on a poor model (engine.quality.result_note): "" for a fair or good one."""
        from ..engine.quality import result_note
        return result_note(getattr(self, "quality", None))

    def _facets_tool_open(self) -> bool:
        """Another tool in the side pane: the dialog is not opened over it (the Log names the way to open it)."""
        from .facets_dialog import FacetsDialog
        host, side = getattr(self, "tool_host", None), getattr(self, "side_stack", None)
        if host is not None and side is not None and side.currentWidget() is host:
            dlg = host.scroll.widget()
            return dlg is not None and not isinstance(dlg, FacetsDialog)
        return False

    # ---- the dialog --------------------------------------------------------------------------------------------
    def open_facets(self, reps, path):
        from .facets_dialog import FacetsDialog
        if self.doc is None:
            return None
        self.show_3d()
        dlg = FacetsDialog(self, reps, path)
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.simplifyRequested.connect(lambda tol, dlg=dlg: self._facets_start(dlg, tol))
        dlg.rejected.connect(self._facets_rejected)
        dlg.finished.connect(lambda _: self.status_ready())
        self.dock_tool(dlg)
        self.facets_dialog = self.element_dialog = dlg
        return dlg

    def _facets_rejected(self):
        job = self.facets_job_
        if job is not None and not job.done:
            job.cancel()
            self._facets_job_end(job)
            self.work.message("Simplify stopped. The model is unchanged.")

    def _facets_start(self, dlg, tol: float):
        from .jobs import facets_job
        self._facets_cancel()
        path = Path(dlg.step_path)
        job = facets_job(path, tol, parent=self)
        self.facets_job_ = job
        job.progress.connect(lambda t: self._facets_progress(dlg, t))
        job.finished.connect(lambda res: (self._facets_job_end(job), self._facets_done(dlg, path, *res)))
        job.failed.connect(lambda t: (self._facets_job_end(job), self._facets_failed(dlg, t)))
        self.busy("Simplifying faceted surfaces")
        job.start()
        return job

    def _facets_progress(self, dlg, text):
        self.busy(text)
        try:
            dlg.set_progress(text)
        except RuntimeError:
            pass

    def _facets_failed(self, dlg, text):
        self.work.message(errors.failed("Simplify", text))
        self.status_ready()
        try:
            dlg.set_error(text)
        except RuntimeError:
            pass

    def _facets_done(self, dlg, original, out, rep):
        """The simplified solid is written: it replaces the model (one undo step; with elements defined, through the
        Review box as Replace geometry does)."""
        self.work.message(done_text(rep, float(rep.get("seconds", 0.0))))
        try:
            dlg.close_accepted()
        except RuntimeError:
            pass
        record = dict(tol=float(rep["tol"]), report=_compact(rep), original=self._private_copy(original))
        return self._apply_facets(self._facets_copy(out, original), record)

    def _facets_copy(self, out, original) -> Path:
        from ..project import _work_dir
        dest = _work_dir() / "geometry" / f"{Path(original).stem}_simplified.step"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, dest)
        return dest

    def _apply_facets(self, path, record, source=None):
        from .commands import ReplaceGeometry
        src = source or getattr(self, "source_step", None)
        if not self.definition.elements:
            self.undo.push(ReplaceGeometry(self, path, self.definition, source=src, facets=record,
                                           text=f"Simplify {Path(src or path).name}"))
            return None
        return self._replace_review(path, source=src, facets=record)

    def _facets_replace(self, path):
        """A new export of a simplified model: simplified the same way first (background), then the Review box."""
        from .jobs import facets_job
        tol = float(self.facets["tol"])
        src = Path(path)
        original = self._private_copy(src)
        self._facets_cancel()
        job = facets_job(original, tol, parent=self)
        self.facets_job_ = job

        def done(res):
            self._facets_job_end(job)
            out, rep = res
            self.work.message(done_text(rep, float(rep.get("seconds", 0.0))))
            record = dict(tol=tol, report=_compact(rep), original=original)
            self._replace_review(self._facets_copy(out, src), source=src, facets=record)
        job.finished.connect(done)
        job.failed.connect(lambda t: (self._facets_job_end(job), self.work.message(errors.failed("Simplify", t)),
                                      self.status_ready(),
                                      self._inform("Replace geometry", f"{src.name} could not be simplified: {t}")))
        self.busy("Simplifying faceted surfaces")
        job.start()
        return job

    def _facets_check_end(self, job):
        """The check ended: it runs silently, the busy bar is not its own."""
        if self.facets_job_ is job:
            self.facets_job_ = None

    def _facets_job_end(self, job):
        if self.facets_job_ is job:
            self.facets_job_ = None
        others = [getattr(self, k, None) for k in ("tier1_job", "paths_job_", "compare_job_", "heal_job_")]
        if not any(j is not None and not j.done for j in others):
            self.busy(None)

    def _facets_cancel(self):
        job = self.facets_job_
        if job is not None and not job.done:
            job.cancel()
        self.facets_job_ = None

    # ---- the project ---------------------------------------------------------------------------------------------
    def _facets_to_project(self) -> dict | None:
        f = self.facets
        if not f or self.project is None:
            return None
        rel = None
        a = f.get("original")
        if a is not None and Path(a).exists():
            dest = self.project.folder / SOURCE_DIR / Path(a).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if Path(a).resolve() != dest.resolve():
                shutil.copy2(a, dest)
            rel = f"{SOURCE_DIR}/{dest.name}"
        return dict(tol=float(f["tol"]), report=f.get("report", {}), original=rel)

    def _facets_from_project(self, p) -> dict | None:
        d = (p.settings or {}).get("facets")
        if not d:
            return None
        a = p.folder / d["original"] if d.get("original") else None
        a = self._private_copy(a) if a is not None and a.exists() else None
        return dict(tol=float(d.get("tol", 1.0)), report=d.get("report", {}), original=a)
