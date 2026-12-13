"""Tier 0 / Tier 1 runs, the progress bar and the results of the main window. A mixin of MainWindow (main_window.py)."""
from __future__ import annotations

import copy
import time
from contextlib import contextmanager

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QDialog, QFileDialog, QLabel, QMessageBox,
                               QHBoxLayout, QProgressBar, QToolButton, QWidget)

from . import errors
from ..engine.tier1 import Tier1Settings, geometry_key
from . import theme
from .panes import DEFAULT_EAR


MARKERS = (("vented box", "fb"), ("Helmholtz tuning", "fb"), ("coupled tuning", "fb"), ("F3", "F3"),
           ("closed box", "fc"), ("pipe resonance", "pipe"), ("quarter-wave", "λ/4"), ("first standing wave", "mode"),
           ("low-pass", "throat LP"), ("1D limit", "1D limit"), ("baffle step", "baffle step"),
           ("floor reflection notch", "floor notch"), ("wall reflection notch", "wall notch"), ("inductance corner", "Le corner"))
TUNINGS = ("vented box", "Helmholtz tuning", "coupled tuning")


def _tuned_port(item: str) -> str:
    """The port of a Tier 0 tuning: second in "Air 1 + Port 2: Helmholtz tuning" and "Air 1 + Port 1 + Air 2: coupled
    tuning", last in "Driver 1: vented box Air 1 + Port 1"; "" when it names none."""
    head, _, rest = item.partition(":")
    parts = rest.split(" + ") if "vented box" in rest else head.split(" + ")
    if len(parts) < 2:
        return ""
    return (parts[-1] if "vented box" in rest else parts[1]).split(" (")[0].strip()


def _marker(item: str) -> str | None:
    """Short axis label for a Tier 0 frequency ("Port 1: pipe resonance" -> "Port 1 pipe"), or None. A tuning is
    named by its port: "Air 1 + Port 1 + Air 2: coupled tuning" -> "Port 1 fb" (VM round 8, N7: the bandpass read
    "fb uncoupled 42   coupled fb uncoupled 53"); _marker_tip says what it is."""
    who = item.split(":")[0]
    for key, short in MARKERS:
        if key in item:
            if key in TUNINGS:
                port = _tuned_port(item)
                return f"{port} {short}" if port else short
            if short.split()[0] in ("fc", "F3", "Le", "baffle", "throat"):
                return short
            return f"{who.split(' + ')[-1]} {short}"
    return None


def _marker_tip(row: dict) -> str:
    """The tooltip of a Tier 0 mark on the plots: for a tuning, its port with its chamber(s); when it shares the
    network with other resonators (a bandpass), that port alone and the system's peaks either side."""
    item = row["item"]
    port = _tuned_port(item) if any(k in item for k in TUNINGS) else ""
    if not port:
        return f"Tier 0: {item}"
    head, _, rest = item.partition(":")
    parts = rest.split("vented box", 1)[1].split(" + ")[:-1] if "vented box" in rest else head.split(" + ")
    chambers = [x.strip() for x in parts if x.strip() and x.strip() != port]
    alone = bool(row.get("uncoupled"))                   # (one port in a box: not 'alone')
    tip = f"Tier 0: tuning of {port}" + (" alone" if alone else "") \
        + (f" with {' and '.join(chambers)}" if chambers else "")
    return tip + (". The system's peaks lie either side." if alone else "")



def compare_peaks(a, b, prominence: float = 0.5) -> str:
    """Impedance peaks of result a against result b (same drivers), one sentence for the Log (the user, 16.11: not
    every comparison): each peak of a with the nearest of b; the count and the largest shift in %, with its driver
    when there are several."""
    from scipy.signal import find_peaks
    shifts, common = [], 0
    for drv in a.Z:
        if drv not in b.Z:
            continue
        common += 1
        pa = a.f[find_peaks(np.abs(a.Z[drv]), prominence=prominence)[0]]
        pb = b.f[find_peaks(np.abs(b.Z[drv]), prominence=prominence)[0]]
        for x in pa[:6]:
            if len(pb):
                y = pb[np.argmin(np.abs(np.log(pb / x)))]
                if abs(np.log(y / x)) < 0.25:
                    d = (x - y) / y * 100
                    shifts.append((abs(d), d, drv, float(x)))
    if not common:
        return "no common driver."
    if not shifts:
        return "no impedance peaks matched."
    _, d, drv, x = max(shifts)
    where = f"{drv}, {x:.1f} Hz" if common > 1 else f"{x:.1f} Hz"
    n = len(shifts)
    return f"{n} impedance {'peak' if n == 1 else 'peaks'}, largest shift {d:+.1f} % at {where}."


def merge_named(lines) -> list[str]:
    """Log lines that differ only in the leading driver's name, as one: "Driver 1: x" ... "Driver 9: x" -> "Drivers
    1-9: x" (the user, 16.11: "So much repeated text in log"); repeated lines once, in their first order."""
    import re
    from ..engine.tier1 import short_names
    groups: dict[str, list] = {}
    for t in lines:
        m = re.match(r"((?:Driver|Passive radiator) \d+)(?=[ :])", t)
        key = t[:m.start(1)] + "\0" + t[m.end(1):] if m else t
        names = groups.setdefault(key, [])
        if m and m.group(1) not in names:
            names.append(m.group(1))
    out = []
    for key, names in groups.items():
        if len(names) > 1:
            out.append(key.replace("\0", short_names(names, plural=True), 1))
        else:
            out.append(key.replace("\0", names[0], 1) if names else key)
    return out


def _without_signal(d) -> str:
    """The definition as JSON without its DSP chain (a chain edit re-weights the drivers' solutions only)."""
    x = d.to_dict()
    x.pop("signal", None)
    import json
    return json.dumps(x, sort_keys=True, default=float)


def _duration(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 120 else f"{seconds / 60:.0f} min"


class AnalysisMixin:
    # ---- analyses -----------------------------------------------------------------------------
    def show_tier0(self, *_, switch=True):
        if self.build is None:
            return
        from ..engine.tier0 import indicators
        model = self.tier1_model if self.tier1_key == geometry_key(self.definition, self._model_settings()) else None
        try:
            rows = indicators(self.build, self.definition, model)
        except Exception as ex:                          # noqa: BLE001 - indicators are informative only
            rows = [dict(item="Tier 0", value=float("nan"), unit="", note=str(ex))]
        self.results.set_tier0(rows)
        self.results.set_tier0_curves(self._tier0_curves(model))
        if rows:
            self.work.set_stage(6, True, f"{len(rows)} indicators")
        else:
            self.work.set_stage(6, None, "waiting")
        if switch:
            self.results.show_tab("Tier 0")

    def _tier0_curves(self, model):
        """The Tier 0 tab's graph: each driver in its ideal closed / vented box, or on an infinite baffle when it has
        no simple box (lines, horns), and their sum at the ears. Needs no Tier 1 run."""
        from ..engine.driver import driver_from_entry
        from ..engine.tier0 import lumped_box, refused_drivers, tier0_curves, tier0_spl
        s = self.tier1_settings
        f = np.geomspace(max(float(s.fmin), 5.0), max(float(s.fmax), 50.0), 300)
        try:
            cur = tier0_curves(self.build, self.definition, model, f)
        except Exception:                                # noqa: BLE001 - informative only
            cur = {}
        refused = refused_drivers(self.definition)       # incomplete entries: not drawn, the table says why
        for d in self.definition.of_kind("driver"):
            if d.name in cur or d.name in refused:
                continue
            try:
                res = lumped_box(driver_from_entry(d.params["driver"]), f, d.params.get("E", 2.83))
            except Exception:                            # noqa: BLE001
                continue
            pos = self.build.surfaces.get(d.name, {}).get("centre") if self.build else None
            cur[d.name] = dict(res, label="Tier 0: on an infinite baffle",
                               position=None if pos is None else np.asarray(pos, float))
        if not cur:
            return dict(f=f, drivers={}, spl={}, refused=refused) if refused else None
        from ..engine.wiring import tier0_wired
        cur, amps = tier0_wired(cur, self.definition.signal, self._driver_E())   # series strings share the voltage
        spl_ = {}
        for e, pt in self._ears().items():
            t = tier0_spl(cur, pt, f)
            if t is not None:
                spl_[e] = t
        return dict(f=f, drivers=cur, spl=spl_, amps=amps)

    def _driver_E(self) -> dict:
        return {d.name: d.params.get("E", 2.83) for d in self.definition.of_kind("driver")}

    def _model_settings(self):
        """The Tier 1 settings the current model was assembled with (a run may differ from the saved settings)."""
        return getattr(self, "run_settings", None) or self.tier1_settings

    def run_tier1(self, *_, whole: bool = False):
        """Assemble Tier 1 in a worker process (meshes, extractions), then solve; re-solve only if cached or stored
        (tier1_store: a Tier 1 and a Tier 2 run switch without a build, B-222). One line mesh, the program's
        (Tier1Settings.resolved). whole: the whole-interior Tier 2 run (Analysis > Tier 2: every inside space Tier 2 for this run, Tier1Settings.whole_t2)."""
        if self.tier2_running():                         # one FEM at a time: its bar and Stop stay with it
            self.work.message("Tier 2 is still running. Stop it or wait.")
            self.st_main.setText("Tier 2 running. Stop it first.")
            return None
        if hasattr(self, "analyses"):                    # a save writing in the background ends first
            self.analyses.wait_saved()
        self._tier2_fresh = set()                        # the FEM computed in this run (the Log's "reused")
        self._run_matched = False                        # B-348: the shown results matched as this run started
        self._t1_task_s = None                           # B-104: this run's Tier 1 estimate (the task's first phase)
        self._t2_task_s = None                           # ... and the Tier 2 popup's (its second)
        self.ensure_build()
        if self.doc is None or self.build is None:
            return None
        if not self.definition.of_kind("driver"):
            from ..engine.assistant import NO_DRIVER
            self._inform("Tier 1", NO_DRIVER)
            return None
        if self.build.errors:
            self._inform("Tier 1", "Fix the definition first:\n" + "\n".join(f"{k}: {v}" for k, v in self.build.errors.items()))
            return None
        errs = [c for c in getattr(self, "checks", []) if c.level == "error"
                and not (whole and self._fem_covers(c))]
        if errs:                                    # e.g. a driver short-circuited in one chamber: no valid result
            self._inform("Tier 1", ("Not run. Fix this setup error first.\n" if len(errs) == 1 else
                                    f"Not run. Fix these {len(errs)} setup errors first.\n")
                         + "\n".join(f"{c.subject}: {c.text}" for c in errs)
                         + "\nAnalysis > Check paths shows the forks and offers the cuts.")
            return None
        settings = Tier1Settings(**{**self.tier1_settings.__dict__, "whole_t2": [] if whole else None})
        if whole:                                        # B-189: over the Tier 2 range only, the popup's plan too
            settings = self._t2_cover(settings)
        if not self._tier2_confirm(settings):            # spaces set to Tier 2: confirm the FEM first (window_tier2)
            return None
        if not whole and getattr(self, "_t2_shown_whole", lambda: False)():
            self.work.message("Tier 1 runs with only the spaces set to Tier 2. The Tier 2 result for all air spaces "
                              "is kept. Analysis > Tier 2 shows it again.")
        settings = self._t2_cover(settings)              # B-115: Tier 1 covers the Tier 2 range in this run
        self._run_matched = self._results_match(whole_run=whole) and self._t2_shown_whole() == whole   # B-348
        self._t2_run_started()                           # the Tier 2 settings of this run: the shown ones from now
        settings = self._t2_fem_whole(settings)          # no new extraction of lines the FEM replaces (R3)
        key = geometry_key(self.definition, settings)
        if self._tier1_stored(key, settings):
            return self._tier1_cached()
        settings = self._large_model_ok(settings)
        if settings is None:
            return None
        key = geometry_key(self.definition, settings)
        if self._tier1_stored(key, settings):
            return self._tier1_cached()
        self.stop_analysis(healing=False)
        from .jobs import tier1_job
        job = tier1_job(self.doc.path, self.definition, settings, parent=self, cache=self.extraction_cache)
        self.tier1_job, self._job_key, self._job_settings = job, key, settings
        job.progress.connect(self._job_progress)
        job.finished.connect(self._tier1_done)
        job.failed.connect(self._tier1_failed)
        self.work.set_stage(7, None, "running...")
        self._tier1_steps_reset()
        self.st_main.setText("Tier 1: starting")
        self.task_begin([("tier1", self._t1_task_s)] + ([("tier2", self._t2_task_s)] if self._t2_task_s else []))
        self.busy("Tier 1: starting")
        if getattr(settings, "whole_t2", None) is None:  # inside Analysis > Tier 2 its own lines say it (16.11)
            self.work.message("Tier 1 started.")
        return job.start()

    STORE_MODELS = 4                 # A3: assembled models kept per session (Tier 1, Tier 2 and a setting or two)

    def _tier1_store_put(self, key, model, settings):
        st = getattr(self, "tier1_store", None)
        if st is None:
            st = self.tier1_store = {}
        st.pop(key, None)
        st[key] = (model, settings)
        while len(st) > self.STORE_MODELS:
            st.pop(next(iter(st)))

    def _tier1_stored(self, key, settings) -> bool:
        """The model for this key is the shown one, or one assembled before in this session (tier1_store): made
        current with its run settings. False: it must be assembled."""
        if self.tier1_model is not None and key == self.tier1_key and self._air_fits(self.tier1_model):
            return True
        model, s = (getattr(self, "tier1_store", None) or {}).get(key, (None, None))
        if model is None or not self._air_fits(model):
            return False
        self.tier1_model, self.tier1_key, self.run_settings = model, key, s
        return True

    def _tier1_cached(self):
        """Run with the geometry unchanged: the Tier 2 FEM if one is due, then the results and the Log's Tier 2 line."""
        def show():
            with self._tier1_showing():
                self._show_tier1()
                self._tier2_log_used(self.tier1_model)
        if not self._tier2_before_show(self.tier1_model, show):
            show()
        return None

    def _fem_covers(self, check) -> bool:
        """B-243: a setup error about an inside air space that Analysis > Tier 2 solves as FEM (B-189). A line's
        parallel paths or a driver with both sides in one space do not stop that run. A driver's own entry does."""
        b = self.build
        if b is None:
            return False
        inside = {r["name"] for r in b.regions if not r["exterior"]}
        hit = inside & {check.region, check.subject}
        if not hit:
            return False
        try:                                             # a group the FEM refuses runs as Tier 1: the error stands
            from ..engine.tier2 import refused_groups
            refused = {n for g in refused_groups(b, self.definition, extra=inside) for n in g}
        except Exception:                                # noqa: BLE001 - not known: the gate as before
            return False
        return not (hit & refused)

    LARGE_RUN_S = 300.0                              # a longer estimate opens the large-model dialog

    def _large_model_ok(self, settings):
        """Before a Tier 1 run: the setup errors and, for a long run, the estimate and the options to shorten it.
        Returns the settings for this run (the dialog's choices apply to it only), or None when the user cancels or
        opens Check paths / the brace definition instead."""
        from ..engine.tier1 import run_estimate
        from .dialogs import LargeModelDialog
        whole = getattr(settings, "whole_t2", None) is not None
        checks = [c for c in getattr(self, "checks", []) if c.level in ("error", "info")
                  and not (whole and c.level == "error" and self._fem_covers(c))]
        try:
            from ..engine.extract_jobs import load_rates
            ex = getattr(self.doc, "extrusion", {}) or {}
            rates = load_rates(self.timing_file())
            est = run_estimate(self.build, self.definition, settings, extruded=bool(ex.get("ok")),
                               rates=rates, axis=int(ex.get("axis", 2)),
                               plan=self._tier1_plan(settings))
        except Exception as ex:                          # noqa: BLE001 - the estimate is advisory
            self.work.message(f"Tier 1 estimate not available. {errors.reason(ex)}")
            return settings
        est["split_region"] = next((c.region for c in checks if c.level == "error"), None)
        self.last_estimate = est
        self._t1_task_s = float(est["seconds"])
        n, k = est["workers"], est["measured_runs"]
        text = (f"Tier 1 estimate: {_duration(est['seconds'])}, {n} process"
                + ("" if n == 1 else "es") + f", {est['memory'] / 1e9:.1f} of {est.get('ram', 0) / 1e9:.0f} GB memory.")
        if est.get("planned"):
            text += f" {est['jobs']} {'job' if est['jobs'] == 1 else 'jobs'} to run, {est['cached']} stored."
        text += (f" Timed from {k} earlier {'job' if k == 1 else 'jobs'} on this computer." if k
                 else " No job timed on this computer yet.")
        if getattr(settings, "whole_t2", None) is None:  # Analysis > Tier 2: its popup gives the estimate
            self.work.message(text)
        from .dialogs import MEMORY_SHARE
        if est["seconds"] < self.LARGE_RUN_S and not est["split_region"] and est["memory"] <= MEMORY_SHARE * est.get("ram", 8e9):
            return settings
        dlg = LargeModelDialog(self, est, checks, settings)
        self.large_dialog = dlg
        if getattr(self, "_no_prompt", False):
            return settings
        r = dlg.exec()
        if r == LargeModelDialog.SPLIT:
            self.check_paths()
            return None
        if r == LargeModelDialog.DEFINE_BRACES:
            self.add_brace()
            return None
        if r != QDialog.Accepted:
            return None
        return Tier1Settings(**{**settings.__dict__, **dlg.options()})

    def _tier1_plan(self, settings, sections: bool = True):
        """B-042: the extraction jobs of this run as Tier 1 plans them (tier1.assemble(plan_only=True) on the window's
        build), with their keys looked up in the extraction cache (the project's saved extractions and this session's):
        the estimate counts only the jobs that will run. None when nothing is cached (the estimate's own count is the
        planner's then) or the plan fails (said in the Log). sections False: no 2.5D test for the lines that run, which
        needs a build (the Tier 2 popup's port lines, B-385)."""
        if settings.braces == "ignore" or self.build is None:
            return None
        from ..engine.tier1 import assemble, section_flags
        try:
            with self.busy_wait("Tier 1: planning the jobs"):
                plan = assemble(self.doc.path, self.definition, settings, plan_only=True, prebuilt=self.build,
                                extraction_cache=dict(self.extraction_cache or {}))
                ex = getattr(self.doc, "extrusion", {}) or {}
                todo = [j for j in plan["jobs"] if j["kind"] == "line" and j["key"] in set(plan["run"])
                        and "section" not in j]          # (B-311: the plan's own test when it keyed by the path)
                flags = {j["line"]: j["section"] for j in plan["jobs"] if j["kind"] == "line" and "section" in j}
                if sections and ex.get("ok") and todo:                # B-206: each line's own 2.5D test (6x6.5's line in 3D)
                    flags.update(section_flags(self.doc.path, self.definition,
                                               [(j["line"], j["a"], j["c"], j["exempt"]) for j in todo]))
                for j in plan["jobs"]:
                    if j["kind"] in ("line", "branch") and j["line"] in flags:
                        j["section"] = flags[j["line"]]
                return plan
        except Exception as ex:                          # noqa: BLE001 - the estimate is advisory
            self.work.message(f"Tier 1 estimate counts no stored results. Planning failed with {type(ex).__name__}: "
                              f"{ex}")
            return None

    def stop_analysis(self, *_, healing: bool = True, resume: bool = False):
        """Stop (ribbon, status bar: resume True): the running Tier 1 run and / or Check paths, and an assembly check or
        healing unless healing is False (a new Tier 1 run leaves them running)."""
        if self._tier2_stop(resume=resume) and resume:   # the FEM: its spaces fall back to Tier 1 (stated); from
            return                                        # Stop (button / ribbon) the results then show; from an
        #                                                   import, open or close everything else stops too. (PySide
        #                                                   calls a *args slot without the clicked flag: the results
        #                                                   never showed after Stop; VM uplink 5 review)
        if self.tier1_job is not None and not self.tier1_job.done:
            self.tier1_job.cancel()
            self.work.set_stage(7, None, "stopped")
            self.work.message("Tier 1 stopped.")
            self.st_main.setText("Tier 1 stopped")
        self.tier1_job = None
        pj = getattr(self, "paths_job_", None)
        if pj is not None and not pj.done:
            pj.cancel()
            self.work.message("Check paths stopped.")
            self.st_main.setText("Check paths stopped")
        self.paths_job_ = None
        cj = getattr(self, "compare_job_", None)
        if cj is not None and not cj.done:
            cj.cancel()
        self.compare_job_ = None
        fv = getattr(self, "field", None)
        if fv is not None and hasattr(fv, "slice"):     # the cavity modes of the section plot (a worker process)
            fv.slice._cancel_modes()
        if healing and hasattr(self, "_heal_cancel"):     # an assembly check or healing (window_healing)
            self._heal_cancel()
        self.busy(None)

    # ---- progress of a running analysis: bar, step, elapsed time and Stop in the status bar ---------------
    def _busy_box(self):
        box = QWidget()
        h = QHBoxLayout(box)
        h.setContentsMargins(0, 0, 6, 0)
        self.st_bar = QProgressBar()
        self.st_bar.setFixedWidth(200)
        self.st_bar.setFixedHeight(16)
        self.st_bar.setTextVisible(False)
        self.st_time = QLabel("")                         # no clock: the bar alone shows the progress (the user,
        self.st_time.setVisible(False)                   # 16.11: "Just have the bar alone.")
        self.st_stop = QToolButton()
        theme.set_icon(self.st_stop, "stop-circle-outline")
        self.st_stop.setToolTip("Stop the running analysis")
        self.st_stop.clicked.connect(lambda *_: self.stop_analysis(resume=True))
        for w in (self.st_bar, self.st_time, self.st_stop):
            h.addWidget(w)
        self.st_busy = box
        box.setVisible(False)
        self.statusBar().addPermanentWidget(box)
        self._busy_t0 = None
        self._busy_timer = QTimer(self)
        self._busy_timer.setInterval(500)
        self._busy_timer.timeout.connect(self._busy_tick)

    TASK_STEPS = 1000                                    # the bar's range while a task runs (its fill by steps)

    def task_begin(self, phases):
        """B-104: one bar for the task the click started, from its start to its end: phases [(name, estimated seconds
        or None)] in order (Tier 1, then the Tier 2 FEM of Analysis > Tier 2). B-141: filled by the steps done, the
        estimates only share the bar between the phases. busy(None) ends it."""
        from .task_progress import TaskProgress
        self._task = TaskProgress(phases, time.time()) if phases else None

    def task_phase(self, name, estimate=None):
        """The task's next phase starts (the Tier 2 FEM after Tier 1); a task starts with it when none runs."""
        task = getattr(self, "_task", None)
        if task is None:
            self.task_begin([(name, estimate)])
        else:
            task.phase(name, time.time(), estimate)

    def busy(self, text, step=None):
        """Show the bar while an analysis runs (step = (k, n), or None for a busy bar); text None hides it. While a task
        runs (task_begin) the steps fill the task's one bar (B-104, B-141)."""
        if "stop" in getattr(self, "actions", {}):
            self.actions["stop"].setEnabled(text is not None)   # Stop is greyed while nothing runs
        if text is None:
            self.st_busy.setVisible(False)
            self._busy_timer.stop()
            self._busy_t0 = None
            self._task = None
            return
        if self._busy_t0 is None:
            self._busy_t0 = time.time()
            self._busy_timer.start()
        self.st_busy.setVisible(True)
        task = getattr(self, "_task", None)
        if task is not None:
            if step and step[1]:
                task.steps(step[0], step[1])
            self.st_bar.setRange(0, self.TASK_STEPS)
        elif step and step[1]:
            self.st_bar.setRange(0, step[1])
            self.st_bar.setValue(step[0])
        else:
            self.st_bar.setRange(0, 0)                   # busy: no known length
        self.st_bar.setToolTip(text)
        self._busy_tick()

    @contextmanager
    def busy_wait(self, text):
        """Blocking work on the GUI thread (a model build, a geometry match, a STEP load): the status bar's busy bar
        and `text` painted before it starts, the wait cursor, no Stop button. Inside a running analysis (its bar
        already shown) only the cursor changes. Painted synchronously, no event processing: no re-entry."""
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication
        own = getattr(self, "st_busy", None) is not None and self._busy_t0 is None
        before = self.st_main.text() if own else None
        if own:
            self.busy(text)
            if "stop" in getattr(self, "actions", {}):
                self.actions["stop"].setEnabled(False)  # nothing to stop: the work is not a job
            self.st_stop.setVisible(False)
            self.st_main.setText(text)
            sb = self.statusBar()
            sb.layout().activate()
            sb.repaint()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            yield
        finally:
            QApplication.restoreOverrideCursor()
            if own:
                self.busy(None)
                self.st_stop.setVisible(True)
                if self.st_main.text() == text:
                    self.st_main.setText(before)

    def _busy_tick(self):
        """The bar alone, no text on it and no clock beside it (the user, 16.11: "Just have the bar alone."; 20.11, B-141:
        no time left, no "Longer than estimated"). A task's bar fills by its steps (task_progress)."""
        self.st_time.setText("")
        self.st_bar.setTextVisible(False)
        task = getattr(self, "_task", None)
        if task is not None and self._busy_t0 is not None:
            self.st_bar.setRange(0, self.TASK_STEPS)
            self.st_bar.setValue(int(round(task.tick() * self.TASK_STEPS)))

    def _job_progress(self, text):
        import re
        m = re.match(r"Tier 1 \[(\d+)/(\d+)\]: (.*)", text)   # the steps in the status bar only: the Log gets the
        step = (int(m.group(1)), int(m.group(2))) if m else None   # run's summary (the user, 16.11)
        what = m.group(3) if m else text.replace("Tier 1: ", "")
        self.st_main.setText(f"Tier 1: {what}")         # the step count is the bar's (one progress indicator)
        self.work.set_stage(7, None, f"{step[0]}/{step[1]} {what}" if step else what)
        self.busy(f"Tier 1: {what}", step)

    @contextmanager
    def _tier1_showing(self):
        """Showing a finished run's results: an error in it still ends the run (bar off, stage and status bar say so,
        a later Run starts) and is reported as before (the error hook: Log line, popup). VM 12.11 S1: the run stayed
        "running..." and each later Run failed again without a word."""
        ok = False
        try:
            yield
            ok = True
        finally:
            if not ok:
                self.busy(None)
                self.work.set_stage(7, False, "results not shown")
                self.work.message("Tier 1 finished, but its results could not be shown. The error follows.")
                self.st_main.setText("Tier 1: results not shown")

    def _tier1_done(self, model):
        self.tier1_job = None
        if self._tier2_before_show(model, lambda: self._tier1_done(model)):   # the Tier 2 FEM first (window_tier2)
            self.tier1_model, self.tier1_key = model, self._job_key
            return
        with self._tier1_showing():
            self._tier1_finish(model)

    def _tier1_finish(self, model):
        self.busy(None)
        self.tier1_model, self.tier1_key = model, self._job_key
        self._t1_fresh_model = model                     # assembled by this run (the Workflow rows, B-235)
        self.run_settings = getattr(self, "_job_settings", None)
        self._tier1_store_put(self._job_key, model, self.run_settings)
        for k, v in getattr(model, "extractions", {}).items():   # newest last (the project keeps the newest)
            self.extraction_cache.pop(k, None)
            self.extraction_cache[k] = v
        try:
            from ..engine.extract_jobs import record_timings
            record_timings(str(self.timing_file()), list(getattr(model, "timings", [])))
        except Exception as ex:                          # noqa: BLE001 - timing records are advisory
            self.work.message(f"Tier 1 run times not recorded. {errors.reason(ex)}")
        ri = getattr(model, "run_info", {})            # one summary line; the steps and their times stay in run_info
        kinds = {}                                       # each kind once, its spaces named before it
        for r in model.regions.values():
            if r.kind != "exterior":
                kinds.setdefault(self._kind_text(r), []).append(r.name)
        from ..engine.definition import names_text
        text = f"Tier 1 done in {model.seconds:.1f} s. " + " ".join(f"{k[:1].upper()}{k[1:]}: {names_text(n)}."
                                                                   for k, n in kinds.items())
        if ri.get("jobs") or ri.get("reused"):
            text += f" Lines: {ri['jobs']} measured, {ri['reused']} reused."
        if ri.get("fem_lines"):
            text += f" Tier 2 covers {', '.join(ri['fem_lines'])} over the whole run."
        self.work.message(text)
        built = set(getattr(self.build, "warnings", None) or [])   # B-167: the geometry's notes (slivers, tiny gaps)
        for w in merge_named([x for x in model.warnings if x not in built]):   # once, at import ("Check: ..."), not
            self.work.message(w)                         # after every run; the drivers' repeats merged
        self._refresh()
        self.show_tier0(switch=False)
        self._show_tier1()
        self._tier2_log_used(model)
        self._log_accuracy()
        self._run_paths_panel(model)

    def _run_paths_panel(self, model):
        """The run's paths (lengths and centrelines from the run, the plan checked against the drawn lines, B-016)
        in the Paths panel after every run, also without Check paths; the tab is not switched (the user, 13.11).
        Shown or wanted (the Paths tab open, the paths in the view, a current Check paths): they become the window's
        paths at once. Else they wait in paths_run: the panel shows them, while the tree, the curves and the view
        keep the air spaces' colours until the Paths tab or the Paths button shows them (_paths_tab adopts them)."""
        from ..engine.paths import MISMATCH, with_model
        t0 = time.time()
        shown = self.work.currentIndex() == self.work.paths_tab
        wanted = shown or self.view.paths_on or self.paths_current() is not None
        pc, prev = self.paths_current(), getattr(self, "paths", None)
        try:
            p = with_model(pc, self.build, self.definition, model)
            p.key = self._paths_key()
            src = self._network_source(pc, getattr(self, "paths_run", None), prev)   # the lines drawn before
            self.with_network(p, src, quiet=True)
        except Exception as ex:                          # noqa: BLE001 - the results stand without the panel
            self.work.message(f"Paths panel not built. {type(ex).__name__}: {ex}")
            return
        for c in p.checks:
            if c.level == "warning" and c.text.startswith(MISMATCH):
                self.work.message(f"Tier 1 warning: {c.text}")
        if wanted:
            self.paths, self.paths_run = p, None
            self._paths_panel_follow(make=True)          # the panel shows the run's plan, as the tree (N4)
            self._refresh()
            if shown:
                self.view.set_paths(self.paths, self.path_colours(), self.build, show=True, **self._paths_view_opts())
        else:
            self.paths_run = p
            self._paths_panel_follow(make=True)          # (no Log line: the panel shows it, 16.11)
        if self.results.result is not None and self.results.meta.get("fem_lines"):
            self.results._line_chosen()                  # B-337: a line with no Tier 1 line reads the run's paths
        self.paths_panel_seconds = time.time() - t0

    @staticmethod
    def _kind_text(r) -> str:
        """A region's kind for the Log: 'line', 'chamber'; a Tier 2 space 'Tier 2' ('Tier 2 and line' when Tier 1
        keeps its line outside the FEM range)."""
        if r.info.get("tier2") or r.kind == "tier2":
            return "Tier 2" + (" and line" if r.kind == "line" else "")
        return r.kind

    def run_air(self):
        """(Air, temperature) of the next run: the project's own air (Simulation settings > Air), else the program's
        (File > Settings > Air). (None, None): standard air, 1.20 kg/m³ and 343 m/s."""
        from ..engine.medium import local_air
        own = getattr(self, "project_air", None)
        if own:
            return local_air(own["T"], own["alt"], own["rh"]), float(own["T"])
        us = getattr(self, "user_settings", None) or {}
        if us.get("air_local"):
            return local_air(us["air_T"], us["air_alt"], us["air_rh"]), float(us["air_T"])
        return None, None

    def apply_air(self):
        """The run's air into the engine (medium.set_air: this process and the jobs it starts). A change marks the
        shown results out of date and the next Run assembles the model again from the cached extractions."""
        from ..engine.medium import AIR, set_air
        before = (AIR.c, AIR.rho)
        set_air(self.run_air()[0])
        if (AIR.c, AIR.rho) == before:
            return
        if getattr(self, "tier1_model", None) is not None:
            self._units_cache = None
            self._tier1_follow_air()
        elif hasattr(self, "_restored_follow") and getattr(self, "results", None) is not None:
            self._restored_follow()                      # results opened with the project, no run since
        if getattr(self, "analyses", None) is not None:
            self.analyses.refresh()                      # the up-to-date ticks follow the air (7.12)

    def air_label(self) -> str:
        """The run's temperature for the results label, ", 7.5 °C", when it is not 20 °C. "" otherwise."""
        T = self.run_air()[1]
        return "" if T is None or abs(T - 20.0) < 1e-9 else f", {T:g} °C"

    @staticmethod
    def _air_fits(model) -> bool:
        """The model was assembled in the air now in use (medium.AIR): density and speed of sound."""
        from ..engine.medium import AIR
        a = getattr(model, "air", None)
        return a is not None and abs(a.c - AIR.c) <= 1e-9 * AIR.c and abs(a.rho - AIR.rho) <= 1e-9 * AIR.rho


    def _tier1_failed(self, text):
        self.tier1_job = None
        self.busy(None)
        self.work.set_stage(7, False, "failed")
        self.work.message(errors.failed("Tier 1", text))     # the technical text in the Log; the popup an error
        self.st_main.setText("Ready")                   # in plain words (B-119: "Exception: Surface 995 does not
        import re                                       # exist" with the information icon)
        plain = not re.match(r"\w*(Error|Exception|Interrupt)\b", text)
        msg = (text[:1].upper() + text[1:] if plain else
               "Tier 1 stopped with an error in the engine. The Log holds the details.")
        if not getattr(self, "_no_prompt", False):
            QMessageBox.critical(self, "Tier 1", msg)

    def _ears(self):
        ears = {e.name: np.asarray(e.params["point"], float) for e in self.definition.of_kind("ear")}
        if not ears:
            p, _ = self.listening_point(1.0)
            if p is not None:
                ears[DEFAULT_EAR] = p
        return ears

    def _units(self, m, ears):
        """The per-driver unit solutions of the current network, kept while only the DSP chain changes (a filter
        edit then re-solves nothing)."""
        import json as _json
        d = self.definition.to_dict()
        d.pop("signal", None)
        from ..engine.medium import AIR
        key = (id(m), AIR.c, AIR.rho, _json.dumps(d, sort_keys=True, default=float),
               _json.dumps({k: list(map(float, v)) for k, v in ears.items()}, sort_keys=True))
        cached = getattr(self, "_units_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        u = m.solve_units(self.definition, ears)
        self._units_cache = (key, u)
        return u

    def _keep_shown(self):
        """A Run that changed nothing: the analysis shown stays, with its row (B-219, B-348)."""
        shown = self.results.result
        self.tier1_result = shown
        self.work.set_stage(7, True, getattr(self, "_stage7", None) or f"{len(shown.f)} frequencies",
                            getattr(self, "_stage7_tip", ""))
        self.st_main.setText("Ready")
        self._t2_mark_stale()

    def _same_analysis(self, r, m):
        """B-348: the analysis (its Analysis tab row) whose curves equal the new result r of model m, made from the
        definition as it is now: the one shown first, else the newest other row. None when there is none. After an
        open the shown one has no model when its FEM field was not kept, so the run assembles it again and solves the
        same. 7.12 (every run a row): an older row matches too when its model was assembled again (a Ctrl+Z back to
        its definition after the store of models moved on): equal curves are the same analysis."""
        ui = getattr(self, "analyses", None)
        res = self.results
        if ui is None or res.result is None or getattr(self, "_tier2_fresh", None):
            return None
        from ..engine.dsp import same_chain
        cur = self.definition.to_json()
        cands = [None if res.meta.get("stale") else ui.shown_entry()] + \
            [k for k in reversed(res.kept) if k["result"] is not res.result]
        for k in cands:
            if k is None:
                continue
            d = k["meta"].get("definition")
            mk = k["meta"].get("model")
            if d is None or d.to_json() != cur or (mk is not None and mk is not m and ui.why_not(k)) \
                    or not same_chain(getattr(k["result"], "signal", None), self.definition.signal):
                continue
            if _same_curves(k["result"], r):
                return k
        return None

    def _show_tier1(self):
        m = self.tier1_model
        self._shown_t1 = (m, self.tier1_key, getattr(self, "run_settings", None))   # (Stop during Analysis > Tier 2
        t0 = time.time()                                                           # comes back to it)
        self._t2_run_own()                               # B-323: by the settings the run started with
        self._tier2_attach(m)                            # Tier 2 N-ports from the cache, or the fallback (stated)
        ears = self._ears()
        from ..engine.tier1 import solve_signal          # each driver's own solution, kept with the result: a chain
        units = self._units(m, ears)                     # edit weights them again with no solve (B-219)
        shown = self.results.result
        from ..engine.dsp import same_chain
        matched, self._run_matched = getattr(self, "_run_matched", False), False   # (this run's only)
        same = shown is not None and not self.results.meta.get("stale") \
            and same_chain(getattr(shown, "signal", None), self.definition.signal)
        if same and (getattr(shown, "units", None) is units or (   # B-348: by value. After an open the driver
                matched and self.results.meta.get("model") is m and not getattr(self, "_tier2_fresh", None))):
            shown.units = units                          # solutions are rebuilt from the file, not the same objects
            self._keep_shown()                           # B-219: Run with nothing changed shows the same analysis,
            return                                       # no new row (6x6.5, VM 27.11 image 29)
        r = solve_signal(m, self.definition, ears, units)
        if len(m.drivers) == 1 and not self.definition.dsp_active() and not r.outputs:
            r.drivers = {}                               # one driver, no chain: no per-driver curve
        r.units, r.signal = units, copy.deepcopy(self.definition.signal)
        k = self._same_analysis(r, m)
        if k is not None:                                # B-348: equal to the analysis shown or a saved one: that
            k["result"].units = units                    # one shown, no "Current, not saved" beside it
            k["meta"]["model"] = m
            if k["result"] is shown:
                self.results.meta["model"] = m
            self.analyses.show_entry(k)
            if k["result"] is shown:                     # (show_entry draws nothing new for the row shown)
                self.results.model_ready()
            self._keep_shown()
            return
        bad = [ear for ear, p in r.p.items() if not np.all(np.isfinite(p))]
        if bad:                                          # never an empty plot without a word
            self.work.message("Tier 1 has no valid solution at "
                              f"{sum(int(np.sum(~np.isfinite(r.p[e]))) for e in bad)} frequencies for "
                              f"{', '.join(bad)}. A node has no path to the rest. Check the paths and the front and "
                              "rear of each driver.")
            self._inform("Tier 1", "No valid solution at some frequencies. See the Log.")
        env = self.definition.environment() + self.air_label()   # "half space, 7.5 °C": the run's air once
        xmax = {}
        for d in self.definition.of_kind("driver"):
            xmax[d.name] = d.params.get("driver", {}).get("Xmax")
        for d in self.definition.of_kind("passive_radiator"):   # a PR's Xmech limits the level too (Max SPL)
            xmax[d.name] = (d.params.get("pr") or {}).get("Xmech")
        first = getattr(self, "tier1_result", None) is None
        # B-162 (the user, 21.11): no run before kept automatically. Saved analyses are the way to compare.
        self._result_definition = self.definition.copy()
        self.tier1_result = r
        self._tier2_notes(m)
        # m.dish_notes (cone volumes, inside air masses) stay on the model: not in the Log (the user, 16.11)
        label, label_tip = self._t2_result_label(m, env, r.f)   # B-118: Tier 2 first when the FEM ran
        poor = self.quality_note() if hasattr(self, "quality_note") else ""
        if poor:                                         # block K: said in the header and once in the Log
            label = f"{label} · {poor}"
            said = getattr(self, "_logged_model_checks", set())
            line = "The results rest on a poor model. Model quality in the tree gives the reason."
            if line not in said:
                self.work.message(line)
                self._logged_model_checks = said | {line}
        from ..engine.medium import AIR
        self.results.set_result(r, dict(label=label, label_tip=label_tip,
                                        xmax=xmax, air=(float(AIR.c), float(AIR.rho)),
                                        short=f"{env}, {time.strftime('%H:%M')}",
                                        invalid=self._invalid_reasons(m),
                                        design=str(getattr(self.doc, "path", "")) or None,
                                        **self._tier1_extras(m, r)))
        st = self.results.status.text()                  # (the label's whole text: an invalid or drive prefix kept)
        self.results.status.setToolTip(f"{label_tip if st == label else st + chr(10) + label_tip}\n{len(r.f)} frequencies. Geometry {m.seconds:.0f} s, "
                                       f"network solve {time.time() - t0:.1f} s.")
        if first and self.results.tabs.isTabVisible(self.results.tab_index("SPL")):   # later runs stay on the
            self.results.tabs.setCurrentIndex(self.results.tab_index("SPL"))              # tab being viewed
        lines = [f"{n} {(x.info.get('path_length') or x.info['length']) * 1e3:.0f} mm"   # as drawn (the user 30.11)
                 for n, x in m.regions.items() if x.kind == "line"]
        fl = (self.results.meta.get("accuracy") or {}).get("f")
        fv = getattr(self, "field", None)
        if fv is not None:                               # the field along the paths follows the new result: its
            fv.result_changed()                          # slider's range, the frequency clipped into it
        fresh = getattr(self, "_t1_fresh_model", None) is m   # assembled in this run, not kept from an earlier one
        self._t1_fresh_model = None
        solve_s = time.time() - t0
        run_s = (m.seconds if fresh else 0.0) + solve_s
        self._stage7 = (f"{len(r.f)} frequencies · {run_s:.1f} s" if run_s < 10 else
                        f"{len(r.f)} frequencies · {_duration(run_s)}") + (f" · valid below {fl:.0f} Hz" if fl else "")
        self._stage7_tip = (
                            (f"Geometry {m.seconds:.1f} s, network solve {solve_s:.1f} s." if fresh else
                             f"Model of the last run kept. Network solve {solve_s:.1f} s.")
                            + (f"\nLines: {', '.join(lines)}." if lines else ""))
        self.work.set_stage(7, True, self._stage7, self._stage7_tip)   # (back when an edit is undone, B-162)
        self._tier1_steps(m, fresh, solve_s)             # B-235: the lines and the network
        self._tier2_stage(m)                             # the Workflow table's Tier 2 row (B-068)
        self._workflow_keep()
        self.st_main.setText("Ready")
        self._t2_mark_stale()                            # Tier 2 settings changed since the Run: still stale

    # ---- B-235: the Workflow table's Tier 1 steps, kept with the result ------------------------------------------
    def _tier1_steps_reset(self, text: str = "waiting"):
        for row in (self.work.T1_LINES, self.work.T1_NETWORK):
            self.work.set_stage(row, None, text)

    def _tier1_steps(self, m, fresh: bool, solve_s: float):
        """The rows after a run: each line's path measurement (mesh points, measured or stored) and the network the
        run solved (its air spaces by kind, the drivers, the solve time)."""
        from .panes import count
        ri = getattr(m, "run_info", {}) or {}
        jobs = list(ri.get("line_jobs") or [])
        lens = {n: x.info.get("path_length") or x.info.get("length") for n, x in m.regions.items()   # as drawn
                if x.kind == "line"}
        if jobs:
            pts = sum(int(j.get("points", 0)) for j in jobs)
            if fresh:
                k = {h: sum(j.get("how") == h for j in jobs) for h in ("run", "stored", "mirror")}
                how = ", ".join(t for t in (f"{k['run']} measured" if k["run"] else "",
                                            f"{k['stored']} stored" if k["stored"] else "",
                                            f"{k['mirror']} mirrored" if k["mirror"] else "") if t)
            else:
                how = "kept from the last run"
            txt = f"{count(len(jobs), 'line')} · {pts:,} mesh points · {how}"
            tips = []
            for j in jobs:
                kind = "2.5D section" if j.get("dim") == 2 else "3D"
                state = ("mirror image, no own measurement" if j.get("how") == "mirror" else
                         "stored result reused" if j.get("how") == "stored" or not fresh else
                         f"measured in {float(j.get('seconds', 0.0)):.1f} s")
                L = lens.get(j["line"])
                tips.append(f"{j['line']}: {kind}, {int(j.get('points', 0)):,} mesh points, {state}."
                            + (f" Length {L * 1e3:.0f} mm." if L else ""))
            if ri.get("mesh"):
                tips.append(f"Mesh: {ri['mesh']}.")
            self.work.set_stage(self.work.T1_LINES, True, txt, "\n".join(tips))
        else:
            fem = ri.get("fem_lines") or []
            self.work.set_stage(self.work.T1_LINES, True, "No line in this run" if not fem else
                                f"None measured. Tier 2 covers {', '.join(fem)}.")
        kinds: dict[str, int] = {}
        for r in m.regions.values():
            if r.kind != "exterior":
                k = self._kind_text(r)
                kinds[k] = kinds.get(k, 0) + 1
        parts = [count(n, k, {"line": "lines", "chamber": "chambers"}.get(k, k)) for k, n in kinds.items()]
        nd = len(getattr(m, "drivers", {}) or {})
        txt = (f"{count(sum(kinds.values()), 'air space')}: {', '.join(parts)} · {count(nd, 'driver')} · "
               f"solve {solve_s:.1f} s")
        tip = "\n".join(f"{n}: {self._kind_text(r)}" for n, r in m.regions.items() if r.kind != "exterior")
        self.work.set_stage(self.work.T1_NETWORK, True, txt, tip)

    WORKFLOW_ROWS = 6                                     # Tier 1, its 2 steps, Tier 2 and its 2 steps

    def _workflow_keep(self):
        """The run's Workflow rows into the result's meta: saved with the project and shown again on open."""
        tbl, rows = self.work.stages, []
        for i in range(7, 7 + self.WORKFLOW_ROWS):
            it, res = tbl.item(i, 0), tbl.item(i, 1)
            rows.append([i, res.text(), res.toolTip(), bool(tbl.isRowHidden(i)), it.text()])
        self.results.meta["workflow"] = rows

    def _workflow_restore(self, meta) -> bool:
        """The rows of the run whose result opened with the project. False: an older project without them."""
        rows = (meta or {}).get("workflow")
        if not rows:
            return False
        tbl = self.work.stages
        for i, text, tip, hidden, label in rows:
            i = int(i)
            if not 7 <= i < 7 + self.WORKFLOW_ROWS:
                continue
            tbl.item(i, 0).setText(label)
            self.work.set_stage(i, None if text in ("waiting", "Not used") or text.startswith("Not used") else True,
                                text, tip)
            tbl.setRowHidden(i, bool(hidden) and not self.T2_STAGE <= i < self.T2_STAGE + 3)   # B-279: always listed
        return True

    def _tier1_extras(self, m, r) -> dict:
        """What the plots need besides the solution: port names for the lines, the Tier 0 textbook curves and
        the Tier 0 frequencies to mark on the axis."""
        from ..engine.tier0 import indicators, tier0_curves, tier0_spl
        roles = self.definition.surface_roles()
        labels, ports = {}, {}
        for ln, d in m.lines.items():
            port = all(roles.get(x) == "port end" for x in (d["a"], d["b"]))
            labels[ln] = self.definition.owner(d["a"]) if port else f"{ln} (line)"
            if port:
                ports[ln] = None                         # its fb: the Tier 0 tuning below (the Line tab's fb)
        from .field_view import fem_only_lines
        fem_lines = fem_only_lines(m)                    # B-337: the FEM covers them over the whole run, no Tier 1
        caps = {x["name"]: x["caps"] for x in (self.build.regions if self.build is not None else [])}
        for ln in fem_lines:                             # line: the Line tab reads the FEM field
            port = len(caps.get(ln, ())) == 2 and all(roles.get(x) == "port end" for x in caps[ln])
            labels[ln] = self.definition.owner(caps[ln][0]) if port else f"{ln} (line)"
            if port:
                ports[ln] = None
        power = {}
        for dd in self.definition.of_kind("driver"):
            e = dd.params.get("driver", {})
            power[dd.name] = (e.get("pe"), e.get("znom") or e.get("Re"))
        try:                                             # each line in its space's colour (the tree, the paths view)
            pc = self.path_colours()
            line_colours = {ln: "#%02x%02x%02x" % tuple(int(round(255 * c)) for c in pc[ln][:3])
                            for ln in [*m.lines, *fem_lines] if ln in pc}
        except Exception:                                # noqa: BLE001 - the default colour
            line_colours = {}
        out = dict(line_labels=labels, ports=ports, ports_alone=[], tier0={}, markers=[], marker_tips={}, power=power,
                   ears=self._ears(), model=m, line_colours=line_colours, fem_lines=fem_lines,
                   definition=getattr(self, "_result_definition", None) or self.definition.copy())
        try:
            from ..engine.polar import accuracy_limit, sources
            from ..engine.radiation import Mirror
            out["sources"] = sources(self.build, self.definition, m)
            out["mirrors"] = [Mirror(axis=fl.params["axis"], value=fl.params["value"]) for fl in self.definition.planes()]
            up = np.zeros(3)
            up[self.definition.up()] = self.definition.up_sign(self.doc.bbox if self.doc is not None else None)
            out["up"] = up
            fem = {n: (lo, hi) for n, (lo, hi, *_) in self._tier2_space_ranges(m).items()}
            out["accuracy"] = accuracy_limit(self.build, self.definition, m, fem=fem,   # logged once per run
                                             frange=(float(r.f[0]), float(r.f[-1])))     # (_tier1_done)
        except Exception as ex:                          # noqa: BLE001 - informative only
            self.work.message(f"Directivity not available. {errors.reason(ex)}")
        try:
            from ..engine.wiring import tier0_wired
            t0, amps = tier0_wired(tier0_curves(self.build, self.definition, m, r.f), self.definition.signal,
                                   self._driver_E())
            out["tier0"] = dict(t0, **amps)              # the groups' loads beside the drivers (Impedance tab)
            out["tier0_spl"] = {e: tier0_spl(out["tier0"], pt, r.f) for e, pt in self._ears().items()}
        except Exception as ex:                          # noqa: BLE001 - the comparison is informative only
            self.work.message(f"Tier 0 curves not available. {errors.reason(ex)}")
        try:                                             # (the marks apart: one failing part keeps the other)
            for row in indicators(self.build, self.definition, m):
                short = _marker(row["item"])
                if row["unit"] == "Hz" and short:
                    out["markers"].append((short, row["value"]))
                    out["marker_tips"].setdefault(short, _marker_tip(row))
                if row["unit"] == "Hz" and row["item"].endswith(("Helmholtz tuning", "coupled tuning")):
                    who = row["item"].split(":")[0].split(" + ")[1:]   # "Air 1 + Port 1: Helmholtz tuning"
                    for ln, fb in list(ports.items()):
                        if fb is None and labels[ln] in who:
                            ports[ln] = row["value"]
                            if row.get("uncoupled"):     # (a bandpass: this port alone, the peaks either side)
                                out["ports_alone"].append(ln)
        except Exception as ex:                          # noqa: BLE001 - the marks are informative only
            self.work.message(f"Tier 0 marks not available. {errors.reason(ex)}")
        try:                                             # a line cut by interfaces: the whole line's marks, not
            from ..engine.tier0 import whole_line_marks   # each piece's c/4L (VM 09.11 FINAL)
            out["whole_line_skipped"], out["whole_lines"] = [], []
            out["markers"], tips = whole_line_marks(m, out["markers"], skipped=out["whole_line_skipped"],
                                                    chains_out=out["whole_lines"])
            out["marker_tips"].update(tips)
        except Exception as ex:                          # noqa: BLE001 - the marks are informative only
            self.work.message(f"Whole-line marks not available. {errors.reason(ex)}")
        fem = self._tier2_space_ranges(m)                # a space solved by the FEM: no Tier 1 marks of its own
        out["markers"] = [(t, fm) for t, fm in out["markers"]   # inside its FEM range ('Air 1 1D limit', 'Air 2 mode')
                          if not any(t.startswith(n + " ") and lo * (1 - 1e-9) <= fm <= hi * (1 + 1e-9)
                                     for n, (lo, hi, *_) in fem.items())]
        return out

    def _log_accuracy(self):
        """Tier 1 accuracy in the log once per run (not on each re-solve or F5)."""
        acc = self.results.meta.get("accuracy") or {}
        r = getattr(self, "tier1_result", None)
        if r is not None and acc.get("f") and acc["f"] < r.f[-1] and acc.get("all_fem"):   # every inside space FEM:
            self.work.message(f"Radiation is valid below {acc['f']:.0f} Hz. The air spaces are Tier 2, the "
                              f"radiation outside is Tier 1. Limit: {acc['reason']}.")
        elif r is not None and acc.get("f") and acc["f"] < r.f[-1]:   # E5: the run goes past what the 1D model holds
            self.work.message(f"Tier 1 is valid below {acc['f']:.0f} Hz. Above it, use Tier 2. "
                              f"Limit: {acc['reason']}.")
        for name, why in self.results.meta.get("whole_line_skipped") or []:   # its pieces keep their own λ/4 marks
            self.work.message(f"{name} shows a λ/4 mark per piece. Reason: {why}.")

    def _tier1_follow_air(self):
        """The air changed (Settings > Air, or the project's air in Simulation settings): the next Run assembles the
        model again from the cached extractions (_air_fits), as the masses of the entries, junctions and faces hold the
        density of their assembly. The results shown stay as they are, out of date (B-162, the user 21.11)."""
        if self.tier1_model is None:
            return
        self._units_cache = None
        self.show_tier0(switch=False)                    # (the closed-form Tier 0 table follows the air at once)
        self._tier1_follow()

    STALE = "Out of date: Run to update"

    def _stale_reason(self) -> str:
        """Why the shown result no longer fits the model (the tooltip of the out-of-date line), "" when it fits: the
        definition differs from the one it was solved with (its DSP chain apart), or the air does."""
        res = self.results
        rd = getattr(self, "_result_definition", None)
        if rd is not None and _without_signal(rd) != _without_signal(self.definition):
            return "The model changed since these results. Run to update them."
        air = res.meta.get("air")
        if air is not None:
            from ..engine.medium import AIR
            if abs(float(air[0]) - AIR.c) > 1e-9 or abs(float(air[1]) - AIR.rho) > 1e-12:
                return "The air changed since these results. Run to update them."
        return ""

    def mark_out_of_date(self, text: str, tip: str, stage: bool = True):
        """The shown result out of date by an edit (B-162): the line beside Run, Up to date gone. Undoing the edit
        brings the result back as it was (_tier1_follow). stage: the Workflow table's Tier 1 row says so too (not for
        an older analysis clicked in the Analysis tab)."""
        res = self.results
        res.set_stale(text, tip)
        res.meta["stale_edit"] = True
        res.meta.pop("stale_settings", None)             # (the edit's line stands until it is undone or Run)
        if stage:
            self._workflow_stale(tip)

    def _workflow_stale(self, tip: str = ""):
        """The user's rule (2.12): the Workflow tab shows the current state. The shown result no longer fits the
        definition (an edit, an Undo or a Redo): the Tier 1 row out of date, the run's steps back to waiting. The run's
        rows stay in the result's meta (_workflow_keep): an Undo back to its definition shows them again."""
        tbl = self.work.stages
        self.work.set_stage(7, None, "out of date", tip)
        for i in range(8, 7 + self.WORKFLOW_ROWS):
            if tbl.item(i, 1).text() != "waiting":
                self.work.set_stage(i, None, "waiting")

    def _workflow_current(self):
        """The shown result fits the definition again (B-162: the edit undone): its run's rows as after the run."""
        res = self.results
        if not self._workflow_restore(res.meta):         # (a result without its rows: the Tier 1 row alone)
            self.work.set_stage(7, True, getattr(self, "_stage7", None) or f"{len(res.result.f)} frequencies",
                                getattr(self, "_stage7_tip", ""))

    def _tier1_follow(self):
        """After an edit (B-162, the user 21.11): the results shown stay as they are until Run. An edit marks them out
        of date and "Up to date" goes; undoing it brings them back as they were. Nothing is solved and no analysis row
        is added. A DSP chain edit is not a model edit: the window's follow_chain weights the shown analysis again
        from its drivers' solutions (B-219)."""
        res = self.results
        if self.tier1_model is None or res.result is None or getattr(self, "_result_definition", None) is None:
            return
        rd = self._result_definition
        why = self._stale_reason()
        if not why:
            if res.meta.get("stale_edit"):               # the edit undone: the result fits the model again
                keep = {k: v for k, v in res.meta.items()
                        if k not in ("stale", "stale_settings", "stale_edit", "stale_text")}
                res.set_result(res.result, keep, keep_view=True)
                self._workflow_current()
            self._t2_mark_stale()                        # B-116: Up to date when the settings fit too
            return
        planes = lambda d: [(e.kind, e.params.get("axis"), round(e.params.get("value", 0), 6)) for e in d.planes()]  # noqa: E731
        if planes(rd) != planes(self.definition):
            self.mark_out_of_date(f"{self.definition.environment().capitalize()}: Run to update",
                                  "The environment changed since these results. Run to update them.")
        else:
            self.mark_out_of_date(self.STALE, why)

    def export_result(self, kind):
        if getattr(self, "tier1_result", None) is None:
            return
        ext = {"frd": "FRD response (*.frd)", "zma": "ZMA impedance (*.zma)"}[kind]
        path, _ = QFileDialog.getSaveFileName(self, f"Export {kind.upper()}", f"{self.doc.path.stem}.{kind}", ext)
        if path:
            try:
                self.results.write(kind, path)
            except OSError as ex:
                self.work.message(f"Export {kind.upper()} failed. {errors.reason(ex)}")
                self._inform(f"Export {kind.upper()}", f"Not written. {errors.reason(ex)}")
                return
            self.work.message(f"Exported {path}")

    def tier1_settings_dialog(self, *_, tab: int = 0):
        from .dialogs import Tier1SettingsDialog
        dlg = Tier1SettingsDialog(self, self.tier1_settings, self._t2())
        dlg.tabs.setCurrentIndex(tab)
        self.settings_dialog_ = dlg
        dlg.accepted.connect(lambda: self._settings_accepted(dlg))
        if getattr(self, "_no_prompt", False):
            return dlg
        dlg.exec()
        return dlg

    def _settings_accepted(self, dlg):
        """Simulation settings, OK: the settings for the next Run. Nothing is solved (B-162) and, without a change,
        nothing happens (B-161: OK alone added a "Current, not saved" row). A change marks the results out of date
        (_t2_mark_stale); set back, they are up to date again."""
        from ..engine.tier2 import Tier2Settings
        air = dlg.air_values() if hasattr(dlg, "air_values") else getattr(self, "project_air", None)
        if air != getattr(self, "project_air", None):    # the project's own air, or the program's again
            self.project_air = air
            self.dirty = True
            self.apply_air()
            if hasattr(self, "_update_title"):
                self._update_title()
        old1, old2 = self.tier1_settings, self._t2()
        new1 = Tier1Settings(**{**old1.__dict__, **dlg.values()})
        new2 = Tier2Settings(**dlg.values2())
        if new1 == old1 and new2 == old2:
            return
        self.tier1_settings, self.tier2_settings = new1, new2
        if new2 != old2:                                 # the shown result keeps its FEM, marked stale (R2, VM 11.11:
            self._tier2_settings_changed(old2)           # it silently became Tier 1 for the new cache key)
        self._t2_mark_stale()
        res = self.results
        same = lambda s: {k: v for k, v in s.__dict__.items() if k not in ("workers", "symmetry")}   # noqa: E731
        if res.result is not None and not res.meta.get("stale") and same(new1) != same(old1) \
                and getattr(self, "_run_inputs", None) is None and getattr(self, "tier1_model", None) is not None:
            res.set_stale("Settings changed. Run to update.",   # (a result saved before its run settings were kept)
                          "Simulation settings > Tier 1 changed since this run. Run to update the results.")
            res.meta["stale_settings"] = True
        if getattr(self, "analyses", None) is not None:
            self.analyses.refresh()                      # the up-to-date ticks follow the settings (7.12)

    def _invalid_reasons(self, m) -> list:
        """Why the result is not valid (the plot label): parallel paths in a line; in a Tier 2 space's line only where
        its FEM is not used (failed, stopped, or a Tier 2 range short of the run's)."""
        info = getattr(m, "run_info", {}) or {}
        out = list(info.get("invalid") or [])
        t2 = info.get("invalid_t2") or {}
        if t2:
            used = {n: u for u in self._tier2_used(m) for n in u["group"]}
            for n, text in t2.items():
                u = used.get(n)
                if u is None:
                    out.append(f"{text}. Tier 2 not used")
                elif not u["whole"]:
                    out.append(f"{text} outside Tier 2 {u['lo']:.0f}-{u['hi']:.0f} Hz")
        return out

    def _inform(self, title, text):
        if getattr(self, "_no_prompt", False):
            self.work.message(f"{title}: {text}")
        else:
            QMessageBox.information(self, title, text)

    def set_region_model(self, caps, model):
        """The space's model (tree, right-click > Model); a 1D line that cannot be planned is said at once (Log, and
        the tree's warning from the setup checks), not only after the run."""
        from ..engine.definition import region_key, same_key
        from .commands import SetRegionModel
        if not caps:                                     # a sliver takes no model (B-121)
            return
        space = next((x for x in (self.build.regions if self.build else []) if same_key(region_key(x), caps)), None)
        if self.definition.region_model(caps) == (model or None):   # the same choice: nothing to change; the tree
            name = space["name"] if space is not None else "Air space"
            label = {None: "Automatic", "chamber": "Chamber", "line": "1D line", "tier2": "Tier 2 (FEM)"}.get(model, model)
            self.work.message(f"{name}: model unchanged, {label}")
            self._refresh()                              # is redrawn all the same (it shows the choice)
            return
        if model == "tier2" and self.build is not None:  # the FEM would refuse the group: not set (the submenu
            from ..engine.tier2 import refusal_if_set     # greys it; this catches any other way in)
            name = space["name"] if space is not None else None
            why = refusal_if_set(self.build, self.definition, name) if name else ""
            if why:
                self.work.message(f"{name} not set to Tier 2: {why}")
                return
        self.undo.push(SetRegionModel(self, caps, model))
        if model != "line" or self.build is None:
            return
        from ..engine.tier1 import line_refusal_of
        r = space
        why = line_refusal_of(self.build, self.definition, r) if r is not None and not r["exterior"] else ""
        if why:
            self.work.message(f"{r['name']}: runs as a chamber, a 1D line is not possible. Reason: {why}.")

    def _tier1_kind_of(self, name) -> str:
        """line / chamber: the Tier 1 kind of a space set to Tier 2, from the last assembled model, else as Check paths
        plans it; chamber when unknown."""
        m = getattr(self, "tier1_model", None)
        r = m.regions.get(name) if m is not None else None
        k = r.info.get("tier1_kind") if r is not None else None
        if k not in ("line", "chamber"):
            try:
                k = self._planned_kinds().get(name)
            except Exception:                            # noqa: BLE001 - no plan: the chamber layout, as before
                k = None
        return k if k in ("line", "chamber") else "chamber"

    def edit_region_losses(self, caps, name):
        """Losses and stuffing of an air space (Tier 1 network only: no new meshing)."""
        from .commands import SetRegionLosses
        from .dialogs import LossesDialog
        kind = self.tree.kinds.get(name)
        if kind not in ("line", "chamber"):              # B-297: before a run and for a Tier 2 space, the Tier 1 kind (a
            kind = self._tier1_kind_of(name)             # line by its stretch, not by a chamber's fill)
        dlg = LossesDialog(self, caps, name, kind, self.definition.region_losses(caps))
        self.losses_dialog = dlg
        if getattr(self, "_no_prompt", False):
            return dlg
        if dlg.exec():
            self.undo.push(SetRegionLosses(self, caps, dlg.losses()))
        return dlg


def _same_curves(a, b, rtol: float = 1e-7) -> bool:
    """Two Tier 1 results with the same frequencies, the same pressure at every ear and the same impedance of every
    driver, to rtol (B-348: a result read from the project against the same run solved again)."""
    fa, fb = np.asarray(a.f, float), np.asarray(b.f, float)
    if fa.shape != fb.shape or not np.allclose(fa, fb, rtol=1e-12, atol=0):
        return False
    for x, y in ((a.p, b.p), (a.Z, b.Z)):
        if set(x) != set(y):
            return False
        for n in x:
            u, v = np.asarray(x[n], complex), np.asarray(y[n], complex)
            if u.shape != v.shape or not np.all(np.abs(u - v) <= rtol * np.maximum(np.abs(v), 1e-30)):
                return False
    return True
