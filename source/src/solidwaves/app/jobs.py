"""Background jobs: long geometry work (Tier 1 assembly) in a separate process, so the window stays responsive
and the job can be cancelled. Gmsh keeps one global model per process, so a worker process also keeps the
interactive builds in the window independent of the job.
"""
from __future__ import annotations

import multiprocessing as mp
import queue

from PySide6.QtCore import QObject, QTimer, Signal


OUT_OF_MEMORY = ("out of memory, the system stopped the analysis process. Close more of the model off with "
                 "interfaces, or ignore the braces")


def _tier1_worker(q, step_path, definition_dict, settings_dict, cache=None):
    try:
        from ..engine.definition import Definition
        from ..engine.tier1 import Tier1Settings, assemble
        d = Definition.from_dict(definition_dict)
        model = assemble(step_path, d, Tier1Settings(**settings_dict), progress=lambda t: q.put(("progress", t)),
                         extraction_cache=dict(cache or {}))
        q.put(("done", model))
    except MemoryError:
        q.put(("error", OUT_OF_MEMORY))
    except Exception as ex:                              # noqa: BLE001 - reported in the window
        q.put(("error", OUT_OF_MEMORY if "BrokenProcessPool" in type(ex).__name__ else f"{type(ex).__name__}: {ex}"))


def _paths_worker(q, step_path, definition_dict, f_limit=500.0, braces="ignore"):
    try:
        from ..engine.definition import Definition
        from ..engine.paths import check_paths, path_network
        d = Definition.from_dict(definition_dict)
        q.put(("progress", "Check paths: the path lines"))
        net = path_network(step_path, d)                 # the lines first, drawn while the spaces are measured (E4)
        q.put(("partial", net))
        q.put(("done", check_paths(step_path, d, progress=lambda t: q.put(("progress", t)), braces=braces,
                                   f_limit=f_limit, network=net)))   # the Mesh method (the Voxel fallback: removed)
    except Exception as ex:                              # noqa: BLE001 - reported in the window
        q.put(("error", f"{type(ex).__name__}: {ex}"))


def _build_worker(q, step_path, definition_dict):
    try:
        from ..engine.definition import Definition, build
        q.put(("done", build(step_path, Definition.from_dict(definition_dict))))
    except Exception as ex:                              # noqa: BLE001 - reported in the tool
        q.put(("error", f"{type(ex).__name__}: {ex}"))


def _pieces_worker(q, step_path, point, normal, openings):
    try:
        from ..engine.definition import section_pieces
        q.put(("done", section_pieces(step_path, point, normal, openings=openings)))
    except Exception as ex:                              # noqa: BLE001 - the tool says so
        q.put(("error", f"{type(ex).__name__}: {ex}"))


def pieces_job(step_path, point, normal, openings=None, parent=None) -> "Job":
    """B-240: the pieces of air on a plane, found while the section view stays free to move."""
    return Job(_pieces_worker, str(step_path), point, normal, openings, parent=parent, daemon=True)


def _load_worker(q, step_path):
    try:
        from ..project import GeometryDocument
        q.put(("done", GeometryDocument.load(step_path)))
    except MemoryError:
        q.put(("error", OUT_OF_MEMORY))
    except Exception as ex:                              # noqa: BLE001 - raised again in the window
        q.put(("error", f"{type(ex).__name__}: {ex}"))


class Job(QObject):
    progress = Signal(str)
    partial = Signal(object)                             # an early result (Check paths: the path lines)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, target, *args, parent=None, daemon=False):
        super().__init__(parent)
        ctx = mp.get_context("spawn")
        self.q = ctx.Queue()
        # not a daemon: a Tier 1 run starts its own worker processes for parallel extraction (they watch it and
        # exit with it when it is stopped); a build starts none and ends with the window (daemon)
        self.proc = ctx.Process(target=target, args=(self.q, *args), daemon=daemon)
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._poll)
        self.done = False

    def start(self):
        self.proc.start()
        self.timer.start()
        return self

    def _poll(self):
        while True:
            try:
                kind, data = self.q.get_nowait()
            except queue.Empty:
                break
            if kind == "progress":
                self.progress.emit(data)
            elif kind == "partial":
                self.partial.emit(data)
            else:
                self._end()
                (self.finished if kind == "done" else self.failed).emit(data)
                return
        if not self.proc.is_alive() and not self.done:
            self._end()
            code = self.proc.exitcode                    # killed by the system (SIGKILL: the out-of-memory killer)
            self.failed.emit(OUT_OF_MEMORY if code in (-9, 137) else f"the worker process ended without a result, "
                             f"exit code {code}")

    def _end(self):
        self.done = True
        self.timer.stop()

    def cancel(self):
        if not self.done:
            self._end()
            if self.proc.pid is not None:                # started
                self.proc.terminate()

    def wait(self, timeout_ms: int = 600000) -> bool:
        """Block (processing events) until the job ends; for tests and scripts."""
        import time

        from PySide6.QtWidgets import QApplication
        t0 = time.time()
        while not self.done and (time.time() - t0) * 1000 < timeout_ms:
            QApplication.processEvents()
            self._poll()
            time.sleep(0.05)
        return self.done


def tier1_job(step_path, definition, settings, parent=None, cache=None) -> Job:
    return Job(_tier1_worker, str(step_path), definition.to_dict(), dict(settings.__dict__), dict(cache or {}), parent=parent)


def paths_job(step_path, definition, parent=None, f_limit=500.0, braces="ignore") -> Job:
    """Check paths in a worker: the Mesh method. braces:
    the Tier 1 run's setting ("defined" / "ignore"), so it plans what Tier 1 runs."""
    return Job(_paths_worker, str(step_path), definition.to_dict(), float(f_limit), str(braces), parent=parent)


def heal_check_job(step_path, parent=None) -> Job:
    """The assembly check (engine.healing.check) in a worker: finished(report)."""
    from ..engine.healing import check_worker
    return Job(check_worker, str(step_path), parent=parent)


def heal_job(step_path, settings=None, parent=None) -> Job:
    """The assembly healing (engine.healing.heal) in a worker: finished((healed STEP path, report))."""
    from ..engine.healing import HealSettings, heal_worker
    s = settings if isinstance(settings, HealSettings) else HealSettings.from_dict(settings)
    return Job(heal_worker, str(step_path), s.to_dict(), parent=parent)


def facets_find_job(step_path, parent=None) -> Job:
    """The faceted-surface check (engine.facets.find_many) in a worker: finished({tolerance: report})."""
    from ..engine.facets import find_worker
    return Job(find_worker, str(step_path), parent=parent, daemon=True)


def facets_job(step_path, tol: float, parent=None) -> Job:
    """The faceted surfaces simplified (engine.facets.simplify) in a worker: finished((new STEP path, report))."""
    from ..engine.facets import simplify_worker
    return Job(simplify_worker, str(step_path), float(tol), parent=parent, daemon=True)


def build_job(step_path, definition, parent=None) -> Job:
    """A definition built in a worker (a tool's trial build on a large model): finished(BuildResult)."""
    return Job(_build_worker, str(step_path), definition.to_dict(), parent=parent, daemon=True)


def load_job(step_path, parent=None) -> Job:
    """A STEP file read for the viewer and the tree (project.GeometryDocument.load) in a worker: finished(document)."""
    return Job(_load_worker, str(step_path), parent=parent, daemon=True)


def tier2_job(step_path, definition, jobs: list, settings, air, parent=None) -> Job:
    """The FEM of the spaces set to Tier 2 (engine.tier2.worker): progress "Tier 2 [k/n]: ...", finished({key: record
    or {"error": text}})."""
    from ..engine.tier2 import worker
    jobs = [dict(j, f=[float(x) for x in j["f"]]) for j in jobs]
    a = dict(rho=air.rho, c=air.c, nu=air.nu, gamma=air.gamma, Pr=air.Pr)
    return Job(worker, str(step_path), definition.to_dict(), jobs, settings.to_dict(), a, parent=parent)


def tier2_check_job(parent=None) -> Job:
    """The Tier 2 self-check (engine.tier2.self_check): finished((ok, text))."""
    from ..engine.tier2 import self_check
    return Job(self_check, parent=parent, daemon=True)


def modes_job(items: list, rho: float, c: float, parent=None) -> Job:
    """The rigid-walled cavity modes of the kept Tier 2 fields (engine.tier2_modes.worker): items [(key, payload,
    terminals, f_top, name)]; progress "Cavity modes of name, k of n", finished({key: result})."""
    from ..engine.tier2_modes import worker
    return Job(worker, list(items), float(rho), float(c), parent=parent, daemon=True)
