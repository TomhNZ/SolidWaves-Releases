"""Check paths in the main window: the job, the Paths panel and the paths in the view. A mixin of MainWindow (main_window.py)."""
from __future__ import annotations

import re

import numpy as np
from PySide6.QtCore import Qt

from . import errors
from ..engine.tier1 import geometry_key
from . import theme
from .commands import AddElement


STEP_RE = re.compile(r" step (\d+)/(\d+)")              # Check paths' progress: "Check paths step i/n: ..."


def no_step(text: str) -> str:
    """A Check paths progress text without its "step i/n": the progress bar shows the steps."""
    return STEP_RE.sub("", text, count=1)


class PathsMixin:
    # ---- Check paths ---------------------------------------------------------------------------------
    def _paths_key(self):
        return geometry_key(self.definition, self.tier1_settings)

    def paths_current(self):
        """The Check paths result for the definition as it is now, or None."""
        p = getattr(self, "paths", None)
        return p if p is not None and p.key == self._paths_key() else None

    PATHS_STALE = "Paths out of date. Run Check paths."

    def paths_stale(self, p) -> bool:
        """The paths p drawn for another definition than the one now (the view's stale_hook)."""
        return bool(getattr(p, "key", "")) and p.key != self._paths_key()

    def paths_view_follow(self):
        """After a definition change: the path lines in the view faded while they are out of date, normal again when
        the definition is back to theirs (the user, 9.12). The status bar says it once when they go out of date."""
        was = self.view.paths_stale
        if self.view.mark_paths_stale() and not was:
            self.st_main.setText(self.PATHS_STALE)

    def _paths_ready(self):
        self.ensure_build()
        if self.build is None or self.doc is None:
            return None
        if self.build.errors:
            self._inform("Check paths", "Fix the definition first:\n" + "\n".join(f"{k}: {v}" for k, v in self.build.errors.items()))
            return None
        if not any(not r["exterior"] for r in self.build.regions):
            from ..engine.paths import no_space_reason
            why = no_space_reason(self.build, self.definition)
            self.work.message("Check paths: no enclosed air space. " + why)
            self._inform("Check paths", f"No enclosed air space. {why}\nDefine the drivers, ports and mouths that "
                                        "close the inside air first.")
            return None
        return True

    def check_paths(self):
        """Quick potential solve of every line (background process, the Mesh method), then the paths panel and the
        paths in the view."""
        if self._paths_ready() is None:
            return None
        from .jobs import paths_job
        job = paths_job(self.doc.path, self.definition, parent=self, f_limit=self.tier1_settings.fmax,
                        braces=self.tier1_settings.braces)
        self.paths_job_, self._paths_job_key = job, self._paths_key()
        job.progress.connect(self._paths_progress)
        job.partial.connect(self._paths_lines)
        job.finished.connect(self._paths_done)
        job.failed.connect(lambda t: (self.busy(None), self.work.message(errors.failed("Check paths", t)),
                                      self._paths_tab(False) if self.work.currentIndex() != self.work.paths_tab else None,
                                      self._inform("Check paths", t)))
        n = sum(1 for r in self.build.regions if not r["exterior"] and r["volume"] >= 1e-5)
        self._paths_n = n + 1                            # the air spaces, then the path network
        self._paths_progress(f"Check paths step 0/{self._paths_n}: starting")
        self.work.message("Check paths started: a quick flow solve of each line on a coarse mesh.")
        return job.start()

    def with_network(self, p, prev=None, quiet=False):
        """The path lines on paths made from a Tier 1 run (the Paths view after a run): the earlier Check paths' lines
        when the drivers and mouths are the same, else computed now (memoised). The old per-space view with labels
        came back without them (VM uplink 5). The run's plan is then checked against the lines (plan_mismatch, B-016).
        quiet: no Log line for the drawing time (the run's paths for the Paths panel: the run logs its own time)."""
        if p is None or getattr(p, "network", None) is not None or self.doc is None:
            return p
        from ..engine.paths import network_key, path_network, plan_mismatch
        net = getattr(prev, "network", None) if prev is not None else None
        if net and net.get("key") == network_key(self.definition):
            p.network = self.shown_network(net, p)
            plan_mismatch(p)                             # also a side's own path in the Routes block, as drawn
                                                         # (own_path_routes, B-050)
            return p
        import time
        t0 = time.time()
        with self.busy_wait("Drawing the path lines"):
            p.network = self.shown_network(path_network(self.doc.path, self.definition), p)
        dt = time.time() - t0
        if dt > 1.0 and not quiet:
            self.work.message(f"Path lines drawn in {dt:.1f} s.")
        plan_mismatch(p)
        return p

    def _network_source(self, *cands):
        """The first of cands whose path lines are for the drivers and mouths as they are now (with_network reuses
        them: no drawing after each run), or None."""
        from ..engine.paths import network_key
        k = None
        for c in cands:
            net = getattr(c, "network", None) if c is not None else None
            if net:
                k = k or network_key(self.definition)
                if net.get("key") == k:
                    return c
        return None

    def shown_network(self, net, paths=None):
        """The path network as the view and the Paths panel show it: one line per air space (the mirror halves of a
        passage left out, P17) unless Paths > Advanced > Mirror halves is on. The whole network stays under "full".
        paths: the Check paths result the network goes with (its kinds clip a Tier 2 space's lines)."""
        if not net or not net.get("lines") or self.build is None:
            return net
        from ..engine.path_network import one_per_space
        try:
            kinds = self._region_kinds()
        except Exception:                                # noqa: BLE001 - no kinds: the lines drawn whole
            kinds = None
        if kinds and "tier2" in kinds.values():          # a Tier 2 space (refused ones too): clipped as its planned
            planned = self._planned_kinds(paths)         # Tier 1 kind (B-037); unknown: drawn whole, as before
            kinds = {n: planned.get(n, k) if k == "tier2" else k for n, k in kinds.items()}
        return one_per_space(net, self.build.regions, bool(getattr(self, "paths_mirror_halves", False)),
                             kinds=kinds, surfaces=self.build.surfaces)

    def _planned_kinds(self, paths=None) -> dict:
        """{space: line / chamber} as Check paths plans the spaces (a Tier 2 one as its Tier 1 kind, a refused group
        as plain Tier 1): from `paths` when it has the spaces (its kinds came from the build Check paths used), else
        paths.planned_kinds on the window's build, kept per build and definition."""
        if paths is not None and getattr(paths, "spaces", None):
            return {n: "line" if s.kind in ("line", "port") else "chamber" for n, s in paths.spaces.items()}
        key = (id(self.build), self.definition.to_json())
        hit = getattr(self, "_planned_cache", None)
        if hit is not None and hit[0] == key:
            return hit[1]
        try:
            from ..engine.paths import planned_kinds
            out = {n: "line" if k == "line" else "chamber"
                   for n, k in planned_kinds(self.build, self.build, self.definition)[1].items() if k != "exterior"}
        except Exception:                                # noqa: BLE001 - unknown: the Tier 2 spaces' lines drawn whole
            out = {}
        self._planned_cache = (key, out)
        return out

    def set_mirror_halves(self, on: bool):
        """Paths > Advanced > Mirror halves: the mirror images that are the other half of a passage drawn too."""
        self.paths_mirror_halves = bool(on)
        for p in (getattr(self, "paths", None), getattr(self, "paths_run", None)):
            if p is not None and getattr(p, "network", None):
                p.network = self.shown_network(p.network, p)
                p._pieces = None
        self._paths_panel_follow()
        self._refresh()
        self.redraw_paths()

    def _mode_chosen(self, mode):
        """The user chose a display mode while the paths show: the paths view keeps it for the session (P6)."""
        if self.view.paths_on:
            self.paths_view_mode = mode

    def _paths_lines(self, net):
        """The path lines, before the spaces are measured (E4: drawn in a few seconds, the quick solve follows)."""
        if not net:
            return
        from ..engine.paths import Paths
        net = self.shown_network(net)
        p = Paths({}, network=net)
        p.key = getattr(self, "_paths_job_key", "")     # (the definition the lines are drawn for)
        if self.work.currentIndex() != self.work.paths_tab and not getattr(self, "_paths_mode_before", None):
            self._paths_mode_before = self.view.mode
            self.view.set_mode(getattr(self, "paths_view_mode", "wireframe"), render=False)
        self.view.set_paths(p, self.path_colours(), self.build, show=True)
        from PySide6.QtWidgets import QLabel                 # the panel says it is one run in two stages (VM5)
        lab = QLabel(f"Stage 1 of 2 done. {len(net.get('lines', []))} path lines drawn.<br>"
                     "Stage 2 of 2 measures lengths, taps and pockets of the air spaces...")
        lab.setWordWrap(True)
        lab.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        lab.setContentsMargins(8, 8, 8, 8)
        self.work.set_paths_panel(lab)

    def _paths_progress(self, text):
        """Check paths' steps k of n on the status bar's progress bar from the start (the engine's "step i/n" read
        and taken out of the text: one progress indicator); the path network is the last step."""
        n = getattr(self, "_paths_n", 0) or 1
        m = STEP_RE.search(text)
        if m:                                            # the lines are step 1, then one step per air space
            k = min(int(m.group(1)) + 1, n)
            text = no_step(text)
        elif "path lines" in text or "path network" in text:
            k = 1
        elif text.startswith("Check paths:"):           # a stage inside a step (the brace guard's builds, the
            k = getattr(self, "_paths_k", None) or 1     # display build): the step it belongs to (R11)
        else:
            k = None
        if k is not None:
            self._paths_k = k
        self.st_main.setText(text)
        self.busy(text, (k, n) if k is not None else None)

    def redraw_paths(self):
        """The paths in the view again (ticks, Details changed) while the Paths tab is open."""
        if self.work.currentIndex() == self.work.paths_tab and self.view.paths_on:
            self.view.set_paths(self.paths_current(), self.path_colours(), self.build, show=True, **self._paths_view_opts())

    def _paths_view_opts(self) -> dict:
        return dict(details=self.paths_details, highlight=getattr(self, "paths_highlight", None))

    def _note_band(self, paths):
        """Check paths without a current run: the route notes for the run range in the Tier 1 settings, below the
        accuracy limit the setup checks give without a run (polar.accuracy_limit: box size, baffle step)."""
        from ..engine.paths import set_note_band
        s = self.tier1_settings
        try:
            from ..engine.polar import accuracy_limit
            lim = accuracy_limit(self.build, self.definition, None).get("f") if self.build is not None else None
        except Exception:                                # noqa: BLE001 - the run range alone
            lim = None
        set_note_band(paths, s.fmin, min(s.fmax, lim) if lim else s.fmax)

    def _paths_panel_follow(self, make=False):
        """The Paths panel built again from self.paths when a Tier 1 run replaced them or made their lengths exact,
        so the panel and the tree show the same plan (VM round 8, N4: after an untick and a run the panel kept the
        superseded Check paths plan, 1.58 m, while the tree showed the run's 1.35 m, and the Out of date note went).
        The run's paths not yet shown (paths_run) take the place of self.paths. make: also when there is no panel yet
        (a run without Check paths before, B-016 follow-up), unless Check paths is running."""
        src = getattr(self, "paths_run", None) or getattr(self, "paths", None)
        dlg = getattr(self, "paths_dialog", None)
        if src is None or (dlg is None and not make):
            return
        from shiboken6 import isValid
        if dlg is not None and not isValid(dlg):         # the tab holds something else (Check paths running)
            return
        job = getattr(self, "paths_job_", None)
        if dlg is None and job is not None and not job.done:
            return
        from .dialogs import PathsDialog
        self.paths_dialog = PathsDialog(self, src)
        self.work.set_paths_panel(self.paths_dialog)
        self.paths_dialog.set_stale(src.key != self._paths_key())

    def _paths_done(self, paths):
        self.busy(None)
        self.st_main.setText("Ready")                    # the last progress step does not stay in the status bar
        paths.key = getattr(self, "_paths_job_key", "")
        paths.network = self.shown_network(getattr(paths, "network", None), paths)
        if self.tier1_model is not None and self.tier1_key == geometry_key(self.definition, self._model_settings()):
            from ..engine.paths import with_model
            paths = with_model(paths, self.build, self.definition, self.tier1_model)
        else:
            self._note_band(paths)
        self.paths, self.paths_highlight, self.paths_run = paths, None, None
        try:                                             # an interface where the passages' mirror plane changes
            from ..engine.path_pieces import plane_change_proposals
            fp = {}                                      # the model's flat faces square to an axis
            for f in (self.doc.faces.values() if getattr(self, "doc", None) is not None else []):
                n = np.asarray(f.normal, float)
                k = int(np.argmax(np.abs(n)))
                if f.type == "Plane" and abs(n[k]) > 0.999:
                    fp.setdefault(k, []).append(float(np.asarray(f.centre)[k]))
            plane_change_proposals(paths, self.build, fp)
        except Exception:                                # noqa: BLE001 - a proposal only (a debug note before,
            pass                                         # not for the Log)
        n = {k: sum(1 for s in paths.spaces.values() if s.kind == k) for k in ("line", "chamber", "port")}
        forks = paths.forks
        from .panes import count
        self.work.message(f"Check paths done in {paths.seconds:.1f} s. {count(len(paths.spaces), 'air space')}: "
                          f"{count(n['line'], 'line')}, {count(n['chamber'], 'chamber')}, {count(n['port'], 'port')}, "
                          f"{count(len(forks), 'fork')}. "
                          + (f"2.5D extrusion along {'XYZ'[paths.extrusion_axis]}. "
                             if getattr(paths, "extrusion_axis", None) is not None else "") + paths.braces)
        for t in getattr(paths, "kept", None) or []:     # sensed plates kept as walls for the quick solve
            self.work.message("Check paths: " + t)
        for t in getattr(paths, "dropped", None) or []:  # fork cuts left out (R2), an entry cut not placed
            self.work.message("Check paths: " + t)
        for c in getattr(paths, "checks", None) or []:   # plan / drawing and run / check mismatches
            if c.level == "warning":
                self.work.message(f"Check paths warning for {c.subject}: {c.text}")
        if not paths.spaces:
            self.work.message("Check paths: no enclosed air space. "
                              + (getattr(paths, "reason", "") or "The inside air reaches the outside."))
        # each space, its route notes and each proposal: in the Paths tab, not repeated in the Log (the user, 16.11)
        self._refresh()
        if getattr(self, "results", None) is not None and self.results.result is not None:
            self.results.paths_changed()                 # the Line tab in the spaces' new colours (VM round 8, N9),
        from .dialogs import PathsDialog                 # a FEM-only line's length and volume (B-347)
        self.paths_dialog = PathsDialog(self, paths)
        self.work.set_paths_panel(self.paths_dialog)
        if self.work.currentIndex() == self.work.paths_tab:
            self._paths_tab(True)                        # already on the tab: show the new paths
        else:
            self.work.setCurrentIndex(self.work.paths_tab)   # the tab shows the paths (wireframe while it is open)
        if paths.proposals:
            n_p, n_t = len(paths.proposals), sum(1 for pr in paths.proposals if pr.get("ticked"))
            self.work.message(f"Check paths proposes {count(n_p, 'interface')}, {n_t} ticked. Review them in the Paths tab.")
        return paths

    def _work_tab(self, i):
        self._paths_tab(i == self.work.paths_tab)

    def _paths_tab(self, on: bool):
        """The Paths tab open: the paths in the view, in the paths view's mode (wireframe until the user chooses another
        while the paths show, P6); leaving it: the paths go, the view mode comes back."""
        v = self.view
        if on:
            if not getattr(self, "_paths_mode_before", None):
                self._paths_mode_before = v.mode
            v.set_mode(getattr(self, "paths_view_mode", "wireframe"), render=False)
            p, r = self.paths_current(), getattr(self, "paths_run", None)
            if p is None and r is not None and r.key == self._paths_key():
                self.paths, self.paths_run, p = r, None, r   # the run's paths in the panel since the run: the tree,
                self._paths_panel_follow()                   # the curves and the panel's swatches take their
                self._refresh()                              # colours now (B-016 follow-up)
                if getattr(self, "results", None) is not None and self.results.result is not None:
                    self.results._draw_line()
            if p is None and self.tier1_model is not None and \
                    self.tier1_key == geometry_key(self.definition, self._model_settings()):
                from ..engine.paths import with_model
                prev = getattr(self, "paths", None)
                p = with_model(None, self.build, self.definition, self.tier1_model)
                p.key = self._paths_key()
                self.with_network(p, self._network_source(getattr(self, "paths_run", None), prev) or prev)
                self.paths, self.paths_run = p, None
                self._paths_panel_follow()
                self._refresh()
            v.set_paths(p, self.path_colours(), self.build, show=p is not None, **self._paths_view_opts())
        else:
            v.set_paths(None, {}, show=False)
            before = getattr(self, "_paths_mode_before", None)
            if before:
                self._paths_mode_before = None
                v.set_mode(before)

    def path_slots(self) -> dict:
        """Each air space's slot of Settings > Colours and its shade: {space: ("path_N", k)}. With the path network a
        space takes the slot of the acoustic line that runs through most of it (2026-11-05: one colour per acoustic
        line), the k-th space along a line its k-th shade (_shade); the spaces no line runs through, the next
        slots; a mirror image its pair's. A right-click on a swatch edits the slot (VM round 8, V19)."""
        out = {}
        n = len(theme.PATHS)
        p = self.paths_current()
        ids, order, n_lines = {}, [], 0
        net = getattr(p, "network", None) if p is not None else None
        if net and net.get("lines") and self.build is not None:
            try:
                from ..engine.path_pieces import for_paths, line_colours, space_colour_ids
                pcs = for_paths(p, self.build)
                lc = line_colours(net)
                ids = space_colour_ids(net, pcs, lc)
                n_lines = 1 + max((c for v in lc["segments"].values() for _, _, c in v), default=-1)
                for li, pl in enumerate(pcs or []):      # the spaces in the order the lines pass them
                    if not net["lines"][li].get("dotted"):
                        order += [pc["space"] for pc in pl if pc["space"] not in order]
            except Exception:                            # noqa: BLE001 - the colours by space
                ids = {}
        shades = {}
        for name in order:
            if name in ids:
                k = shades.get(ids[name], 0)
                out[name] = (f"path_{ids[name] % n + 1}", k)
                shades[ids[name]] = k + 1
        i = n_lines
        for r in (self.build.regions if self.build is not None else []):
            if r["exterior"] or r["volume"] < 1e-5 or r["name"] in out:
                continue
            out[r["name"]] = (f"path_{i % n + 1}", 0)
            i += 1
        if p is not None:
            from ..engine.paths import mirror_partner
            for s in p.spaces.values():
                other = mirror_partner(s)
                if other:
                    if other in out and s.name in out and list(out).index(other) < list(out).index(s.name):
                        out[s.name] = out[other]
        return out

    def path_colours(self) -> dict:
        """One colour per air space (the tree's swatch, its curves and its path in the view): its slot's colour
        (path_slots), the second space along a line a shade of it (lighter in the dark theme, darker in the light)."""
        out = {k: _shade(theme.PATHS[int(key[5:]) - 1], sh) for k, (key, sh) in self.path_slots().items()}
        return {k: tuple(int(c[j:j + 2], 16) / 255 for j in (1, 3, 5)) for k, c in out.items()}

    def space_colour(self, name) -> str | None:
        """An air space's colour as the tree and the paths view show it now (hex), or None (the Line tab draws its
        line in it: Settings > Colours and a theme switch apply, VM round 8, N9)."""
        c = self.path_colours().get(name)
        return None if c is None else "#%02x%02x%02x" % tuple(int(round(255 * x)) for x in c[:3])

    def show_paths(self, on: bool):
        """The Paths button in the view: the paths in the 3D view (from Check paths or the last Tier 1 run; Check
        paths runs when there are none), the tab below as it is (VM 12.11 U1); off: the paths go."""
        if on:
            have = self.paths_current() is not None or (self.tier1_model is not None and
                                                        self.tier1_key == geometry_key(self.definition, self._model_settings()))
            if not have:
                self.view.set_paths(None, {}, show=False)
                self.check_paths()
                return
        self._paths_tab(on)

    def apply_cuts(self, cuts: list, label="Check paths: cuts"):
        """Add interfaces (boundary params from Check paths) as boundary elements, one undo step; then check again."""
        from ..engine.definition import Element
        from .panes import count as _count
        if not cuts:
            return
        count = lambda: sum(1 for r in self.build.regions if not r["exterior"] and r["volume"] >= 1e-4)
        n0 = count()
        self.undo.beginMacro(label)
        for prm in cuts:
            self.undo.push(AddElement(self, Element("boundary", self.definition.unique_name("Cut"), dict(prm))))
        self.undo.endMacro()
        n1 = count()
        if n1 > n0 + 2 * len(cuts):                      # a cut crossed more than its passage: not applied
            self.undo.undo()
            self._inform("Check paths", f"Cuts not applied. {_count(len(cuts), 'cut')} divided the air into {n1} spaces "
                         f"instead of {n0 + len(cuts)}.\nUntick the cuts that cross other passages. Or place interfaces "
                         "with the Boundary tool where the paths view shows the forks.")
            return
        added = [e.name for e in self.definition.of_kind("boundary")][-len(cuts):]
        from ..engine.tier1 import throat_cuts           # B-122: a cut where a chamber meets a line is a throat, as
        thr = set(throat_cuts(self.build, self.definition, added))   # the user would set it (an interface would make
        if thr:                                          # the chamber part of the line)
            self.undo.undo()
            cuts = [dict(prm, role="throat") if nm in thr else prm for nm, prm in zip(added, cuts)]
            self.undo.beginMacro(label)
            for prm in cuts:
                self.undo.push(AddElement(self, Element("boundary", self.definition.unique_name("Cut"), dict(prm))))
            self.undo.endMacro()
            added = [e.name for e in self.definition.of_kind("boundary")][-len(cuts):]
            self.work.message(f"Check paths: {', '.join(sorted(thr))} added as "
                              f"{'throats' if len(thr) > 1 else 'a throat'}, where a chamber meets a line.")
        open_ = [(nm, prm) for nm, prm in zip(added, cuts) if prm.get("pocket") and self.build.status(nm)[0] == "incomplete"]
        if open_:                                        # a pocket cut that closes nothing off: the pocket is open
            self.undo.undo()                             # elsewhere (a slit finer than the voxels): leave it out
            keep = [prm for prm in cuts if not any(prm is p_ for _, p_ in open_)]
            where = ", ".join("(" + ", ".join(f"{x * 1e3:.0f}" for x in p_["point"]) + ") mm" for _, p_ in open_)
            self.work.message(f"Check paths: {_count(len(open_), 'pocket interface')} not added at {where}. The pocket "
                              "stays open to its space elsewhere.")
            if keep:
                self.undo.beginMacro(label)
                for prm in keep:
                    self.undo.push(AddElement(self, Element("boundary", self.definition.unique_name("Cut"), dict(prm))))
                self.undo.endMacro()
            self._inform("Check paths", f"{len(keep)} of {_count(len(cuts), 'interface')} added. Not added at {where}.\n"
                         "Reason: the pocket stays open to its space elsewhere. A gap in the model may be narrower than "
                         "the voxel grid.")
            if not keep:
                return
        self.check_paths()


def _shade(hexc: str, k: int) -> str:
    """The k-th shade of a line colour: lighter in the dark theme, darker in the light (k = 0: the colour itself)."""
    if k <= 0:
        return hexc
    c = [int(hexc[j:j + 2], 16) for j in (1, 3, 5)]
    t = min(0.55, 0.3 * k)
    to = 255 if theme.MODE == "dark" else 0
    return "#%02x%02x%02x" % tuple(int(round(x + (to - x) * t)) for x in c)
