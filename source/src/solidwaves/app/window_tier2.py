"""Tier 2 (FEM) of the spaces set to it, in the Tier 1 run: the confirmation before a long run, the background FEM
with a progress bar and Stop, the cache, the fallback to the space's Tier 1 model (always stated), the self-check. A mixin of
MainWindow; engine side: engine/tier2.py."""
from __future__ import annotations

import re
import time

import numpy as np

from PySide6.QtWidgets import QDialog

from . import errors
from ..engine import tier2 as T2


def fem_left_out(err: dict) -> list[str]:
    """The Tier 2 popup's checks for the spaces left out of the FEM ({space: reason}), one sentence per reason with
    the spaces named together (B-364: "Air 2 runs as Tier 1, not in the FEM. Reason: no driver or opening." once per
    space): "Air 2-4 run as Tier 1, not in the FEM. They have no driver or opening." """
    from ..engine.definition import names_text
    by = {}
    for gn, why in err.items():
        by.setdefault(str(why).rstrip("."), []).append(gn)
    out = []
    for why, names in by.items():
        many = len(names) > 1
        head = f"{names_text(names)} {'run' if many else 'runs'} as Tier 1, not in the FEM."
        tail = f"{'They have' if many else 'It has'} {why}." if why == T2.NO_OPENING else f"Reason: {why}."
        out.append(f"{head} {tail}")
    return out

_SWEPT = False                       # the stale session folders deleted once per process (_tier2_reset)
_MODEL_TEXT = {None: "Automatic", "chamber": "Chamber", "line": "1D line", "tier2": "Tier 2 (FEM)"}


SAME_T1 = ("workers", "symmetry", "quality")   # not part of a result's inputs: the same result either way. "quality":
#                                                a run's inputs stored before 30.11 (one line mesh since)


def t1_inputs(d: dict | None) -> dict:
    """The Tier 1 settings a result is made with, for comparing a stored run's inputs with the current ones."""
    return {k: v for k, v in (d or {}).items() if k not in SAME_T1}


def _t2_text(s) -> str:
    """Tier 2 settings, short: 'auto range, 40 frequencies, auto mesh, mesh quality High, losses on, reduced model'."""
    from .analysis_dialogs import quality_text
    rng = "auto range" if not s.fmin and not s.fmax else f"{s.fmin or 'auto'}-{s.fmax or 'auto'} Hz"
    return (f"{rng}, {s.n if s.n else 'auto'} frequencies, "
            f"{'auto mesh' if not s.h else f'mesh {s.h * 1e3:g} mm'}, mesh quality {quality_text(s.order)}, "
            f"losses {'on' if getattr(s, 'losses', True) else 'off'}, "
            f"{'direct solver' if getattr(s, 'solver', 'reduced') == 'direct' else 'reduced model'}")


class Tier2Mixin:
    # ---- state -------------------------------------------------------------------------------------------
    def _t2(self):
        """Settings, cache {key: record}, failed {key: reason} (this session), the run permission."""
        if not hasattr(self, "tier2_settings"):
            self.tier2_settings = T2.Tier2Settings()
        if not hasattr(self, "tier2_cache"):
            self.tier2_cache = {}
        if not hasattr(self, "_tier2_failed"):
            self._tier2_failed = {}
        if not hasattr(self, "tier2_fields"):
            self.tier2_fields = {}                        # key -> tier2_field.FemField (in memory, Analysis tab budget)
        return self.tier2_settings

    def _t2_due(self, key) -> bool:
        """The FEM of `key` is solved at the next run: not stored. A stored group with the same key (geometry, range,
        mesh and settings) is reused: the same result (B-116, the user 18.11: no Re-run)."""
        return key not in self.tier2_cache

    def _t2_cover(self, t1settings):
        """B-115: the Tier 1 settings of a run with Tier 2 (Analysis > Tier 2, or a space set to Tier 2) extended to
        cover the Tier 2 range (tier2.cover); the Tier 1 settings themselves are not changed."""
        whole = getattr(t1settings, "whole_t2", None) is not None
        if whole:                                        # B-189: Analysis > Tier 2 runs over the Tier 2 range only
            return T2.cover_whole(t1settings, self._t2())
        if not self._t2_build_groups()[0]:
            return t1settings
        return T2.cover(t1settings, self._t2())

    def _t2_sig(self):
        path = getattr(self.doc, "path", None)
        key = (str(path), path.stat().st_mtime if path is not None and path.exists() else 0)
        if getattr(self, "_t2_sig_cache", (None,))[0] != key:
            self._t2_sig_cache = (key, T2.geometry_signature(path))
        return self._t2_sig_cache[1]

    def _t2_job_list(self, groups, t1settings, s2=None, rule: str = "space", definition=None) -> list[dict]:
        """[{key, name, group, caps, terminals, h, auto, f, volume, estimate, rule}] for groups [(names, caps lists,
        volume, terminals)]; s2: the Tier 2 settings (default: the current ones); rule: the mesh rule ("space": the
        per-space Tier 2 of the Model menu, "whole": the whole-interior run); definition: the run's (default: the
        window's)."""
        from ..engine.medium import AIR
        s2 = s2 or self._t2()
        d = definition if definition is not None else self.definition
        f = s2.freqs(t1settings)
        out = []
        for g, caps, vol, terms in groups:
            h = s2.mesh_size(vol, t1settings, AIR, points=self._t2_points(g, vol, s2, len(f), rule, d))
            cap = s2.mesh_cap(vol, t1settings, AIR)      # B-315: the measured mesh held to the cap (auto size)
            parts = T2.key_parts(self.build, d, g, terms, rule) if self.build is not None else {}
            key = T2.cache_key(self._t2_sig(), d, caps, terms, h, s2.order, f, AIR, losses=s2.losses,
                               solver=s2.solver, mesh_cap=cap, **parts)    # B-142: the solver in the key
            e = T2.estimate(vol, h, s2.order, len(f))
            nterms = T2.loss_terms(d, caps) if s2.losses else 0      # B-332: the check's matrices
            sw = T2.sweep_seconds(e["per_f"] / T2.PER_F_PER_FACTOR, len(f), s2.solver, e["dofs"], len(terms),
                                  volume=vol, f_lo=float(f[0]) if len(f) else 0.0, f_hi=float(f[-1]) if len(f) else 0.0)
            e.update(per_f=sw["per_f"], seconds=T2.MESH_SECONDS + sw["seconds"])   # (by the solver: reduced / direct)
            out.append(dict(key=key, name=T2.group_name(g), group=g, caps=[list(c) for c in caps], terminals=terms,
                            h=h, auto=not s2.h, f=f, volume=vol, estimate=e, rule=rule, top=s2.top(t1settings),
                            mesh_cap=cap, loss_terms=nterms))
        return out

    def _t2_points(self, group, volume, s2, n, rule, definition):
        """points(h): a FEM group's mesh points at size h as the popup estimates them, for the auto size's cap (B-315,
        Tier2Settings.mesh_size): tier2.estimate_whole for a whole-interior group, tier2.estimate for a space."""
        if rule == "whole" and self.build is not None:
            return lambda h: T2.estimate_whole(self.build, definition, group, h, s2.order, n)["dofs"]
        return lambda h: T2.estimate(volume, h, s2.order, n)["dofs"]

    def _t2_whole_definition(self):
        """The definition of a whole-interior run (tier2.whole_interior_definition: every inside space Tier 2); the
        window's own is not changed."""
        key = (id(self.build), self.definition.to_json())
        c = getattr(self, "_t2_whole_def_cache", None)
        if c is None or c[0] != key:
            c = (key, T2.whole_interior_definition(self.build, self.definition))
            self._t2_whole_def_cache = c
        return c[1]

    @staticmethod
    def _t2_counts(s2, t1settings, f) -> dict:
        """B-150: the popup's frequency counts. n: the count set, as typed or Auto (Tier2Settings.count); n_fem: the
        frequencies the FEM solves, the edge band above the range included (B-066, Tier2Settings.freqs), for the
        time; edge_note: the band in one sentence for the range's tooltip ("" without a band)."""
        n, k = int(s2.count(t1settings)), len(f)
        note = ""
        if k > n and len(f):
            more = k - n
            word = "frequencies" if more != 1 else "frequency"
            note = f"The FEM goes on to {float(f[-1]):.0f} Hz with {more} more {word} to blend into Tier 1."
        return dict(n=n, n_fem=max(k, n) if k else n, edge_note=note)

    def _t2_extended(self, t1settings) -> str:
        """'Tier 1 runs 10-1000 Hz in this run to cover the Tier 2 range.' when the run's Tier 1 range is extended
        (_t2_cover), else ''. Analysis > Tier 2: '' (its range is the Tier 2 range, B-189)."""
        if getattr(t1settings, "whole_t2", None) is not None:
            return ""
        run = self._t2_cover(t1settings)
        if run.fmin >= t1settings.fmin and run.fmax <= t1settings.fmax:
            return ""
        return f"Tier 1 runs {run.fmin:g}-{run.fmax:g} Hz in this run to cover the Tier 2 range."

    def _t2_build_groups(self, definition=None):
        """Tier 2 groups from the window's build (before a run): [(names, caps, volume, terminals)]; errors
        {group name: text}. definition: the run's (a whole-interior run's copy; default the window's)."""
        from ..engine.tier1 import region_kinds
        if self.build is None:
            return [], {}
        d = definition if definition is not None else self.definition
        kinds = region_kinds(self.build, d)
        regs = {r["name"]: r["caps"] for r in self.build.regions if not r["exterior"]}
        vol = {r["name"]: r["volume"] for r in self.build.regions}
        out, err = [], {}
        walls = T2.cap_walls(d.surface_roles())
        for g in T2.groups(regs, kinds, set(self.build.drivers), walls):
            terms = T2.build_terminals(self.build, d, g)
            if not terms:
                err[T2.group_name(g)] = T2.NO_OPENING
                continue
            out.append((g, [sorted(regs[n]) for n in g], sum(vol[n] for n in g), terms))
        return out, err

    def _t2_model_groups(self, model):
        roles = self.definition.surface_roles()
        regs = {n: r.surfaces for n, r in model.regions.items()}
        out, err = [], {}
        for g in T2.groups(regs, T2.model_kinds(model), set(model.drivers), T2.cap_walls(roles)):
            terms = [t["surface"] for t in T2.group_terminals(model, g, roles)]
            if not terms:
                err[g] = T2.NO_OPENING
                continue
            out.append((g, [sorted(regs[n]) for n in g], sum(model.regions[n].volume for n in g), terms))
        return out, err

    @staticmethod
    def _t2_range(model):
        """The Tier 1 range of an assembled model (its grid before the Tier 2 points were merged in)."""
        from types import SimpleNamespace
        st = getattr(model, "tier2", None)
        f = st.f1 if st is not None and st.f1 is not None else model.f
        return SimpleNamespace(fmin=float(f[0]), fmax=float(f[-1]))

    # ---- before a run: refused groups, stored models that match no space, the Tier 2 command ---------------
    def _t2_def_state(self):
        """(refused {space: reason}, refusal-if-set {space: reason}, unmatched [entries]) for the build and the
        definition as they are (cached on both)."""
        b = self.build
        key = (id(b), self.definition.to_json())
        c = getattr(self, "_t2_state_cache", None)
        if c is not None and c[0] == key:
            return c[1]
        refused, refusal, unmatched = {}, {}, []
        if b is not None:
            refused = {n: why for g, why in T2.refused_groups(b, self.definition).items() for n in g}
            for r in b.regions:
                if r["exterior"] or r["volume"] < 1e-5 or self.definition.model_of(r) == T2.TIER2:
                    continue
                why = T2.refusal_if_set(b, self.definition, r["name"])
                if why:
                    refusal[r["name"]] = why
            from ..engine.definition import unmatched_settings   # a model or stuffing no run uses (B-255)
            unmatched = [dict(e) for e in unmatched_settings(self.definition, b)]
        out = (refused, refusal, unmatched)
        self._t2_state_cache = (key, out)
        return out

    def _tier2_refused(self) -> dict:
        return self._t2_def_state()[0]

    def _tier2_refused_fallbacks(self) -> dict:
        """{space: (Tier 1 kind, reason)} of the refused Tier 2 spaces (the tree's row and warning): the kind they run
        as, from the last run when it is current, else by the rule on the definition without them."""
        ref = self._tier2_refused()
        if not ref:
            return {}
        from ..engine.tier1 import geometry_key, region_kinds
        m = self.tier1_model
        if m is not None and self.tier1_key == geometry_key(self.definition, self._model_settings()) \
                and all(n in m.regions for n in ref):
            kinds = {n: m.regions[n].kind for n in ref}
        else:
            kinds = region_kinds(self.build, T2.without_refused(self.build, self.definition)[0])
        return {n: ("line" if kinds.get(n) == "line" else "chamber", why) for n, why in ref.items()}

    def _tier2_tree_state(self):
        """Before the tree is drawn: Tier 2 greyed in the Model submenu where the FEM would refuse it (the reason as
        its tooltip), stored models that match no space (a warning on Air domains), the Tier 2 command's state; each
        new finding once in the Log."""
        refused, refusal, unmatched = self._t2_def_state()
        self.tree.t2_refusal, self.tree.unmatched = refusal, unmatched
        said = getattr(self, "_t2_state_said", set())
        groups = {}
        for n, why in refused.items():
            groups.setdefault(why, []).append(n)
        for why, names in groups.items():
            line = (f"Tier 2 not possible: {why}. {', '.join(sorted(names))} run{'s' if len(names) == 1 else ''} as "
                    "Tier 1.")
            if line not in said:
                self.work.message(line)
                said.add(line)
        # (the settings that match no space: an error of the setup checks, engine.assistant, in the Log once)
        self._t2_state_said = said
        act = getattr(self, "actions", {}).get("tier2")
        if act is not None:                              # the whole interior as FEM: whenever there is a build
            on = self.build is not None
            act.setEnabled(on)
            act.setToolTip("All air spaces as FEM. Shows the time and memory first" if on
                           else "No model. Import a STEP file first")

    def _carry_region_models(self, before, after) -> list[str]:
        """A definition step (undo command): the models and stuffing set on spaces follow their air, B-259
        (engine.definition.follow_settings). One Log line per change, the models dropped in one line. Stuffing without
        a clear successor is asked (_ask_stuffing). All of it is part of the step's undo. Without prompts (scripts,
        tests) nothing is asked: the stuffing stays, and bind_settings places it by its point as before B-259."""
        if self.doc is None or not (before.region_names or any(e.get("model") or e.get("losses")
                                                               for e in before.region_models)):
            return []                                    # B-322: names follow their air too
        try:
            from ..engine.definition import follow_settings
            res = follow_settings(before, self._build_definition(before), after, self._build_definition(after))
        except Exception as ex:                          # noqa: BLE001 - the step goes on; said, not silent
            self.work.message(f"Air space settings not carried over. {type(ex).__name__}: {ex}")
            return []
        for t in res.lines:
            self.work.message(t)
        for q in res.asks:
            self._ask_stuffing(after, q)
        return res.lines

    def _ask_stuffing(self, definition, ask) -> bool:
        """B-259: stuffing whose space went without a clear successor. A small dialog: Move to Air N (the spaces by
        their share of its air), Drop it, Cancel. Cancel keeps it as it is, an unused setting the setup check lists
        until it is answered: its point is cleared, so no build places it. Changes `definition` in place; True when
        answered."""
        from PySide6.QtWidgets import QMessageBox

        from ..engine.definition import answer_stuffing, ask_text
        if getattr(self, "_no_prompt", False):
            return False
        box = QMessageBox(self)
        box.setObjectName("stuffing_ask")
        box.setWindowTitle("Stuffing")
        box.setIcon(QMessageBox.Question)
        box.setText(ask_text(ask, definition))
        moves = {box.addButton(f"Move to {n}", QMessageBox.AcceptRole): k for n, k, _ in ask["options"][:3]}
        drop = box.addButton("Drop it", QMessageBox.DestructiveRole)
        cancel = box.addButton(QMessageBox.Cancel)
        cancel.setToolTip("The stuffing stays an unused setting. Air domains > Place unused stuffing asks again")
        if moves:
            box.setDefaultButton(next(iter(moves)))
        box.exec()
        hit = box.clickedButton()
        if hit in moves:
            said = answer_stuffing(definition, ask, moves[hit])
            if said:                                     # B-322: measured from a surface of the new space
                self.work.message(said)
        elif hit is drop:
            answer_stuffing(definition, ask, None)
        else:
            e = definition._find_entry(ask["caps"])
            if e is not None:
                e.pop("point", None)
            return False
        return True

    def place_unused_stuffing(self):
        """Air domains > Place unused stuffing: each stuffing setting that matches no space asked again (move it to a
        space or drop it), one undo step. Model settings that match no space are dropped with their Log line."""
        from ..engine.definition import stale_settings
        from .commands import ReplaceRegionModels
        if self.build is None:
            return
        d = self.definition.copy()
        res = stale_settings(d, self.build)
        for t in res.lines:
            self.work.message(t)
        for q in res.asks:
            self._ask_stuffing(d, q)
        if d.region_models != self.definition.region_models:
            self.undo.push(ReplaceRegionModels(self, d.region_models, "Place unused stuffing"))

    def run_tier2(self, *_):
        """Analysis > Tier 2: the whole interior as FEM for this run (every inside space Tier 2, drivers and passive
        radiators with both sides inside split as two terminals, ports as air); the
        stored per-space models (Model menu) are not changed. The confirm popup comes first."""
        if self.build is None:
            self.work.message("Tier 2: no model. Import a STEP file first.")
            return None
        return self.run_tier1(whole=True)

    def set_all_tier2(self, model):
        """Air domains > Model > All inside spaces: Tier 2 (FEM) / Automatic, one undo step. Spaces the FEM would
        refuse are skipped (named in the Log)."""
        from .commands import SetRegionModels
        if self.build is None:
            return
        d = self.definition.copy()
        changes, skipped = [], []
        from ..engine.definition import region_key
        for r in self.build.regions:
            key = region_key(r)                          # (None: a sliver or the Exterior, skipped: B-121)
            if key is None:
                continue
            if model == T2.TIER2:
                if d.region_model(key) == T2.TIER2:
                    continue
                why = T2.refusal_if_set(self.build, d, r["name"])
                if why:
                    skipped.append((r["name"], why))
                    continue
            elif d.region_model(key) is None:
                continue
            d.set_region_model(key, model)
            changes.append((key, r["name"]))
        label = _MODEL_TEXT.get(model, "Automatic")
        if changes:
            self.undo.push(SetRegionModels(self, [(c, model) for c, _ in changes],
                                           f"All inside spaces: {label}"))
        by = {}                                          # B-364: the spaces skipped for one reason named together
        for n, why in skipped:
            by.setdefault(why, []).append(n)
        from ..engine.definition import names_text
        self.work.message(f"All inside spaces set to {label}: " + (", ".join(n for _, n in changes) or "no change")
                          + "." + "".join(f" {names_text(ns)} skipped. Reason: {why.rstrip('.')}."
                                          for why, ns in by.items()))

    def prune_unmatched(self):
        """Air domains > Remove unused: the stored models and stuffing that match no space dropped (one undo step)."""
        from .commands import PruneRegionModels
        un = self._t2_def_state()[2]
        if not un:
            return
        self.undo.push(PruneRegionModels(self, [e["caps"] for e in un]))
        self.work.message(f"Air domains: {len(un)} unused setting{'s' if len(un) != 1 else ''} removed.")

    # ---- before the run: the confirmation ----------------------------------------------------------------
    def _tier2_confirm(self, t1settings) -> bool:
        """Before a run with Tier 2 spaces whose FEM is not cached: the settings, DOFs and time; Run / Settings /
        Cancel. True: go on (Tier 2 may run after Tier 1). A whole-interior run (t1settings.whole_t2) has its own
        popup (_t2_whole_confirm)."""
        self._t2()
        self._tier2_allow = False
        if getattr(t1settings, "whole_t2", None) is not None:
            return self._t2_whole_confirm(t1settings)
        while True:
            groups, err = self._t2_build_groups()
            for gn, text in err.items():
                self.work.message(f"Tier 2 not possible for {gn}: {text}. It runs as Tier 1.")
            if not groups:
                return True
            if self.tier2_settings.empty(t1settings):
                lo, hi = self.tier2_settings.range(t1settings)
                self.work.message(f"Tier 2 range {lo:g}-{hi:g} Hz is empty. The spaces run as Tier 1. Set f min below "
                                  "f max in Simulation settings > Tier 2.")
                return True
            jobs = self._t2_job_list(groups, t1settings)
            missing = [j for j in jobs if self._t2_due(j["key"])]
            cached = [j["name"] for j in jobs if not self._t2_due(j["key"])]
            if cached:
                self.work.message(f"Tier 2: stored result reused for {', '.join(cached)}.")
            if not missing:
                return True
            s2 = self.tier2_settings
            plan = dict(range=s2.range(t1settings), order=s2.order, jobs=missing, cached=cached,
                        lossy=bool(s2.losses), extended=self._t2_extended(t1settings),
                        losses=self._t2_plan_losses(self.definition, missing) if s2.losses else None,
                        **self._t2_counts(s2, t1settings, jobs[0]["f"]))   # B-150: the count set shown
            from .analysis_dialogs import Tier2ConfirmDialog, quality_text
            dlg = Tier2ConfirmDialog(self, plan)
            self.tier2_dialog = dlg
            if getattr(self, "_no_prompt", False):
                r = QDialog.Accepted
            else:
                r = dlg.exec()
            if r == Tier2ConfirmDialog.SETTINGS:
                sd = self.tier1_settings_dialog(tab=1)
                if getattr(self, "_no_prompt", False) or sd is None:
                    return False
                continue
            if r == QDialog.Accepted and dlg.over is not None:
                self.work.message(f"Tier 2 not run. {dlg.over.text()}")
                return False
            if r != QDialog.Accepted:                    # (closed: nothing in the Log, B-127)
                return False
            self._tier2_failed = {}                       # a new run tries the failed spaces again
            self._tier2_allow = True
            from ..engine.extract_jobs import available_memory
            self._t2_plan_free, self._t2_row_s = available_memory(), {}   # B-343: the run checks against it
            self._t2_task_s = sum(j["estimate"]["seconds"] for j in missing)   # B-104: the task's Tier 2 phase
            lo, hi = plan["range"]
            for j in missing:
                e = j["estimate"]
                self.work.message(f"Tier 2 run of {j['name']}: {lo:g}-{hi:g} Hz, {plan['n']} frequencies, mesh "
                                  f"{j['h'] * 1e3:.0f} mm{', auto' if j['auto'] else ''}, mesh quality "
                                  f"{quality_text(s2.order)}. Est. time {e['seconds']:.0f} s, {e['dofs'] / 1e3:.0f} k "
                                  "mesh points.")
            ext = self._t2_extended(t1settings)
            if ext:
                self.work.message(ext)
            return True

    # ---- the whole-interior run: plan, popup, measurement (design 7) ---------------------------------------------
    MEASURE_PER_F = T2.PER_F_PER_FACTOR  # seconds per frequency = this x one timed factorisation (the solves, the
    #                                      field kept; checked against the run in test_v89)
    MEASURE_BUDGET_S = 8.0               # the popup times a P2 factorisation only when predicted within this (design 7:
    #                                      the measurement in about 10 s); above it the time is extrapolated
    MEASURE_WATCHDOG_S = 40.0            # the factorisations still running this long after every row has its DOFs:
    #                                      stopped (their rows keep the extrapolated values)
    VM_FACTOR = 3.0                      # the user's Windows VM against this container (the note in the popup)
    MEASURE_MESH_S = 180.0               # B-208: a group's mesh in the popup still running this long after the last row
    #                                      (or the start): the measurement stopped, the rows keep the formula estimate

    TIMING_KINDS = {"SuperLU": ("tier2_factor_real", "tier2_factor_complex"),
                    "PARDISO": ("tier2_pardiso_real", "tier2_pardiso_complex")}   # (lossless, lossy) per solver

    @staticmethod
    def _t2_lib() -> str:
        """The sparse solver the FEM processes will use (PARDISO or SuperLU), known without loading MKL here."""
        from ..engine.sparse_solve import expected_solver
        return expected_solver()

    def _t2_machine(self, lib: str | None = None) -> tuple[float, int]:
        """(factor, n): this computer's factorisation speed against the container's (tier2.solver_model(lib)["k"]), the
        median over the factorisations the popup timed here with that solver (TIMING_KINDS: memory MB and seconds of
        the real factorisation of a lossless run, from the solver's min_mb on, smaller ones are overhead; the complex
        timings of "tier2_factor" before 13.11 are not used; and the complex factorisation of a lossy run, step 3:
        against the model's real time at the real memory, times complex_time); (1, 0) before the first."""
        import json
        lib = lib or self._t2_lib()
        m = T2.solver_model(lib)
        real, cplx = self.TIMING_KINDS.get(lib, self.TIMING_KINDS["SuperLU"])
        try:
            data = json.loads(open(self.timing_file(), encoding="utf-8").read())
        except Exception:                                # noqa: BLE001 - no record yet
            return 1.0, 0
        r = [x["seconds"] / T2.factor_seconds(x["cells"] * 1e6, lib=lib) for x in data.get(real, [])
             if x.get("seconds", 0) > 0 and x.get("cells", 0) >= m["min_mb"]]
        r += [x["seconds"] / (m["complex_time"] * T2.factor_seconds(x["cells"] * 1e6 / m["complex_lu"], lib=lib))
              for x in data.get(cplx, []) if x.get("seconds", 0) > 0 and x.get("cells", 0) >= m["min_mb"]]
        return (float(np.median(r)), len(r)) if r else (1.0, 0)

    def _t2_record_factor(self, rec):
        """A factorisation timed by the popup (memory MB, seconds; by its solver) into this computer's timing file
        (_t2_machine)."""
        from ..engine.extract_jobs import record_timings
        lib = rec.get("solver") or "SuperLU"
        lib = "PARDISO" if str(lib).startswith("PARDISO") else "SuperLU"
        if not rec.get("factored") or rec.get("lu_bytes", 0) < T2.solver_model(lib)["min_mb"] * 1e6:
            return
        try:
            real, cplx = self.TIMING_KINDS[lib]
            record_timings(str(self.timing_file()), [dict(kind=cplx if rec.get("lossy") else real,
                                                          cells=rec["lu_bytes"] / 1e6, seconds=float(rec["factor_s"]))])
        except Exception:                                # noqa: BLE001 - advisory
            pass

    def _t2_record_rates(self, recs):
        """Each component solved directly: its DOFs and seconds per frequency into this computer's timing file (a
        reduced-model run's average per frequency is not a rate per factorisation)."""
        from ..engine.extract_jobs import record_timings
        samples = [dict(kind="tier2", cells=float(r["ndof"]), seconds=float(r["per_f"])) for r in recs
                   if r.get("per_f", 0) > 0 and len(r.get("f", [])) >= 2 and r.get("method", "direct") == "direct"]
        try:
            record_timings(str(self.timing_file()), samples)
        except Exception:                                # noqa: BLE001 - advisory
            pass

    def _t2_record_rom(self, pairs, cores=None):
        """B-332: each reduced-model run's learned rates (tier2.rom_samples, with the popup's measurement and the
        run's cores) into this computer's timing file (_t2_rom)."""
        from ..engine.extract_jobs import record_timings
        samples = [x for rec, mrec in pairs for x in T2.rom_samples(rec, mrec, cores=cores)]
        try:
            record_timings(str(self.timing_file()), samples)
        except Exception:                                # noqa: BLE001 - advisory
            pass

    def _t2_rom(self, lib: str | None = None) -> dict:
        """B-332: this computer's reduced-model rates learned from its runs (tier2.rom_rates), {} before the first."""
        import json
        try:
            data = json.loads(open(self.timing_file(), encoding="utf-8").read())
        except Exception:                                # noqa: BLE001 - no record yet
            return {}
        return T2.rom_rates(data, lib or self._t2_lib())

    def _t2_whole_plan(self, t1settings) -> dict:
        """The popup's plan of a whole-interior run: range, frequencies, one row per FEM component {key, name, group,
        caps, terminals, h, f, volume, estimate (the formula, scaled by this computer's Tier 2 runs), split (drivers
        and passive radiators with both faces inside), ports_air, refine (finest driver / port-end
        cells), cached (the record when in the cache), measured}, the spaces counted, checks, free memory; the
        estimate is tier2.estimate_whole (the refined rim, driver and, straight only, bore cells counted) at this computer's
        speed (_t2_machine); geometry "curved" or "straight" (tier2.GEOMETRY_ORDER, the measurement's own order replaces
        it: a straight fallback)."""
        from ..engine.definition import PORT_ENDS, port_end
        from ..engine.extract_jobs import available_memory
        s2 = self._t2()
        d = self._t2_whole_definition()
        groups, err = self._t2_build_groups(d)
        rows = self._t2_job_list(groups, t1settings, rule="whole", definition=d)
        lib = self._t2_lib()
        model = T2.solver_model(lib)
        scale, runs = self._t2_machine(lib)
        rom = self._t2_rom(lib)
        b = self.build
        bores = {}
        for e in self.definition.of_kind("port"):
            ends = {port_end(e.name, k) for k in PORT_ENDS}
            bores[e.name] = (ends, [r["name"] for r in b.regions if not r["exterior"] and ends <= set(r["caps"])])
        meas = getattr(self, "_t2_measured", {}) or {}
        free = available_memory()
        for j in rows:
            e = T2.estimate_whole(b, d, j["group"], j["h"], s2.order, len(j["f"]), factor_k=model["k"] * scale,
                                  lib=lib)
            if not e["lu_model"]:                        # (the uniform formula: this computer's speed)
                e["per_f"] *= scale
            if s2.losses:                                # (the complex factorisation of the lossy run: measured factor)
                e["per_f"] *= model["complex_time"]
                e["memory"] *= model["complex_lu"]
            e["seconds"] = T2.MESH_SECONDS + len(j["f"]) * e["per_f"]
            j["estimate"] = e
            j["lossy"] = bool(s2.losses)
            j["split"] = sorted({T2.terminal_cap(t)[0] for t in j["terminals"] if T2.terminal_cap(t)[1]})
            g = set(j["group"])
            j["ports_air"] = [p for p, (_, bo) in bores.items() if bo and set(bo) <= g]
            ref = {}
            curved = T2.GEOMETRY_ORDER["whole"] == 2
            for x in T2.refine_plan(b, d, j["group"], j["h"]):   # (cap, size, reach[, RIM]): as the run meshes
                k = "drivers" if x[0] in b.drivers else "port rims" if len(x) > 3 else "port ends"
                ref[k] = min(ref.get(k, 1.0), x[1])
            if not curved:                               # (straight E7 rule only: curved cells keep a bore's area)
                for x in T2.bore_plan(b, d, j["group"], j["h"]):
                    k = "port bores" if x[0] in g else "port rims"   # (a bore of the group, or the rim of a port
                    ref[k] = min(ref.get(k, 1.0), x[1])               # end whose bore is a Tier 1 line)
            j["refine"] = sorted(ref.items())
            j["geometry"] = "curved" if curved else "straight"
            j["cached"] = None if self._t2_due(j["key"]) else self.tier2_cache.get(j["key"])
            j["solver"] = s2.solver
            j["lib"] = lib
            j["rom"] = rom
            j["measured"] = meas.get(j["key"])
            j["free"] = free                             # B-353: the check the row plans, by the plan's memory
        losses = self._t2_plan_losses(d, rows) if s2.losses else None
        lo, hi = s2.range(t1settings)
        spaces = sum(len(j["group"]) for j in rows)
        checks = fem_left_out(err)                       # B-084, B-364: one sentence per reason
        note = (f"this computer's speed, {runs} timed solve{'s' if runs != 1 else ''}" if runs else
                "a reference computer's speed")
        from ..engine.compute import memory_share
        counts = self._t2_counts(s2, t1settings, rows[0]["f"] if rows else [])   # B-150: the count set shown, the
        return dict(range=(lo, hi), order=s2.order, **counts,                     # solved count for the time
                    extended=self._t2_extended(t1settings),
                    match=bool(rows) and all(j.get("cached") for j in rows) and self._results_match(whole_run=True),
                    solver=s2.solver, ppo=None if s2.n else T2.POINTS_PER_OCTAVE, rows=rows, spaces=spaces,
                    checks=checks, free_ram=free, lossy=bool(s2.losses), losses=losses,
                    definition=d, rate_note=note, factor_k=model["k"] * scale, lib=lib,
                    workers=int(getattr(t1settings, "workers", 0) or 0),
                    budget_s=self.MEASURE_BUDGET_S, mem_limit=memory_share() * free if free else None,
                    slow_note="" if runs else "A slower computer takes longer.")

    def _t2_plan_losses(self, d, rows) -> dict:
        """The losses a lossy whole-interior run applies, for the popup: {applied: [texts], qp_inside: [ports]}.
        applied: the spaces' stuffing and QB (tier2.loss_spec / spec_texts; with the last assembled model, QB only on
        a chamber and a line's stretch along its centreline, as the run), each port's QP at its outer FEM terminal;
        qp_inside: ports with a QP whose bore is air in the FEM and has no outer terminal (both
        ends inside: QP not applied at the FEM frequencies)."""
        from ..engine.definition import PORT_ENDS, port_end
        model = getattr(self, "tier1_model", None)
        applied, inside = [], []
        for j in rows:
            names = list(j["group"])
            try:
                spec = T2.loss_spec(d, j["caps"], model, names) if model is not None else T2.loss_spec(d, j["caps"])
            except Exception:                            # noqa: BLE001 - a previous model of another build
                spec = T2.loss_spec(d, j["caps"])
            applied += T2.spec_texts(spec, j["caps"], names)
        terms = {T2.terminal_cap(t)[0] for j in rows for t in j["terminals"]}
        air = {p for j in rows for p in j.get("ports_air", [])}
        for e in self.definition.of_kind("port"):
            qp = e.params.get("QP")
            if not qp:
                continue
            if e.name in air:
                if {port_end(e.name, k) for k in PORT_ENDS} & terms:
                    applied.append(f"{e.name}: QP {qp:g} at its outer end")
                else:
                    inside.append(e.name)
        return dict(applied=applied, qp_inside=inside)

    def _t2_tier1_seconds(self, t1settings) -> float:
        """B-385: the Tier 1 jobs an Analysis > Tier 2 run makes before the FEM, the port bores' lines, by the Tier 1
        estimate of the jobs not stored. 0 when an earlier Tier 1 run stored them, or the plan is not known."""
        try:
            from ..engine.extract_jobs import load_rates
            from ..engine.tier1 import run_estimate
            plan = self._tier1_plan(t1settings, sections=False)
            if plan is None or not plan["run"]:
                return 0.0
            ex = getattr(self.doc, "extrusion", {}) or {}
            est = run_estimate(self.build, self.definition, t1settings, extruded=bool(ex.get("ok")),
                               rates=load_rates(self.timing_file()), axis=int(ex.get("axis", 2)), plan=plan)
            return float(est["seconds"])
        except Exception:                                # noqa: BLE001 - the estimate is advisory
            return 0.0

    def _t2_whole_confirm(self, t1settings) -> bool:
        """The confirm popup of a whole-interior run (design 7): opens with the estimate, the measurement replaces
        it. Run: True (the FEM may run after Tier
        1); Settings...: the Tier 2 settings, then the popup again; Cancel: False."""
        from .analysis_dialogs import Tier2WholeDialog, _duration, quality_text
        while True:
            s2 = self.tier2_settings
            if s2.empty(t1settings):
                lo, hi = s2.range(t1settings)
                self.work.message(f"Tier 2 range {lo:g}-{hi:g} Hz is empty. Nothing to run. Set f min below f max in "
                                  "Simulation settings > Tier 2.")
                return False
            plan = self._t2_whole_plan(t1settings)
            plan["tier1_s"] = self._t2_tier1_seconds(t1settings)
            if not plan["rows"]:
                self.work.message("Tier 2: no air space with a driver or opening. Nothing to run."
                                  + "".join(f" {c}." for c in plan["checks"]))
                return False
            dlg = Tier2WholeDialog(self, plan)
            self.tier2_dialog = dlg
            self._t2_measure(plan)
            if getattr(self, "_no_prompt", False):
                r = QDialog.Accepted
            else:
                r = dlg.exec()
            self._t2_measure_stop()
            if r == Tier2WholeDialog.SETTINGS:
                sd = self.tier1_settings_dialog(tab=1)
                if getattr(self, "_no_prompt", False) or sd is None:
                    return False
                continue
            if r != QDialog.Accepted:                    # (closed: nothing in the Log, B-127)
                return False
            if dlg.over_memory or dlg.over_dofs:
                self.work.message(f"Tier 2 not run. {dlg.warning.text()}")
                return False
            plan = dlg.plan
            self._tier2_failed = {}                       # a new run tries the failed components again
            self._tier2_allow = True
            n = int(plan.get("n_fem") or plan["n"])      # B-343: the run checks against the popup's free memory.
            self._t2_plan_free = plan.get("free_ram") or None   # B-332: the Log's "Est. time was" is the row's
            self._t2_row_s = {r["key"]: float(dlg.row_values(r, n)["seconds"]) for r in plan["rows"]
                              if not r.get("cached")}
            total = dlg.total_seconds
            self._t2_task_s = total - dlg.tier1_seconds   # B-104: the task's Tier 2 phase, Tier 1's is its own
            lo, hi = plan["range"]
            est = _duration(total)                       # B-367: the total, and the solve where it differs (the
            solve = _duration(getattr(dlg, "solve_seconds", total))   # popup's rows, without the FEM's start)
            est += f" in all, {solve} for the solve" if solve != est else ""
            self.work.message(f"Tier 2 run of all air spaces: {lo:g}-{hi:g} Hz, {plan['n']} frequencies, mesh quality "
                              f"{quality_text(plan['order'])}. Est. time {est}."
                              + (f" {plan['extended']}" if plan.get("extended") else ""))
            for c in plan["checks"]:
                self.work.message(f"Tier 2 check: {c}.")
            return True

    def _t2_measure(self, plan):
        """The worker job "measure" (tier2.measure_mesh / measure_factor) for the components not cached and not
        measured: each meshed as the run will mesh it with a P1 factorisation of that mesh (the DOFs and the predicted
        LU memory and time within seconds), then one P2 factorisation at the highest frequency timed where predicted
        within MEASURE_BUDGET_S and the memory limit; the popup's rows follow each step. A factorisation still running
        MEASURE_WATCHDOG_S after the last row got its DOFs is stopped (its row stays extrapolated)."""
        from PySide6.QtCore import QTimer
        from ..engine.medium import AIR
        from .jobs import tier2_job
        todo = [j for j in plan["rows"] if not j.get("cached") and not j.get("measured")]
        dlg = getattr(self, "tier2_dialog", None)
        if not todo or self.doc is None:
            if dlg is not None:
                dlg.set_measuring(False)
            return None
        hi = plan["range"][1]
        n = int(plan.get("n_fem") or plan["n"])
        others, mine = [], {j["key"] for j in todo}      # B-332: the rows measured before run beside these
        for r in plan["rows"]:
            if not r.get("cached") and r.get("measured") and "error" not in r["measured"] and r["key"] not in mine:
                g = T2.group_estimate(r["measured"], n, r.get("solver", "direct"), len(r["terminals"]),
                                      float(r.get("volume", 0.0)), rom=r.get("rom"), free=plan.get("free_ram"),
                                      terms=r.get("loss_terms"), **self._t2_band(r["f"]))
                others.append([g["seconds"], g["memory"]])
        jobs = [dict(job="measure", key=j["key"], name=j["name"], caps=j["caps"], terminals=j["terminals"], h=j["h"],
                     mesh_cap=j.get("mesh_cap"), est_dofs=float((j.get("estimate") or {}).get("dofs") or 0.0),
                     workers=int(plan.get("workers", 0) or 0), f=[hi], f_probe=hi, rule="whole",
                     budget_s=plan.get("budget_s"), mem_limit=plan.get("mem_limit"), factor_k=plan.get("factor_k"),
                     lib=plan.get("lib"), lossy=bool(plan.get("lossy")), free=plan.get("free_ram") or None, n=n,
                     solver=j.get("solver", "direct"), volume=float(j.get("volume", 0.0)), rom=j.get("rom"),
                     loss_terms=j.get("loss_terms"), others=others, **self._t2_band(j["f"])) for j in todo]
        job = tier2_job(self.doc.path, plan["definition"], jobs, self._t2(), AIR, parent=self)
        self.tier2_measure_job = job
        keys = {j["key"] for j in todo}

        def measured():
            return getattr(self, "_t2_measured", {}) or {}

        names = {j["key"]: j["name"] for j in todo}

        def say_failed(keys, text):
            """B-164: a measurement that failed, once in the Log, the rows of one reason in one line (the popup says
            it beside the bar)."""
            from ..engine.definition import names_text
            told = getattr(self, "_t2_measure_told", None) or set()
            self._t2_measure_told = told
            new = [k for k in keys if (k, text) not in told]
            if not new:
                return
            told.update((k, text) for k in new)
            self.work.message(f"Tier 2 popup: measuring {names_text([names.get(k, k) for k in new])} failed. Reason: "
                              f"{str(text).rstrip('.')}. The popup shows the formula estimate.")

        import time as _time
        job._last_row = _time.time()

        def mesh_watchdog(job=job):
            """B-208: gmsh on a faceted model ran 28 min in the popup's measuring process. A row not in after
            MEASURE_MESH_S: the measurement stopped, the rows not measured keep the formula estimate."""
            if job is not getattr(self, "tier2_measure_job", None) or job.done or keys <= set(measured()):
                return
            if _time.time() - job._last_row < self.MEASURE_MESH_S:
                QTimer.singleShot(5000, mesh_watchdog)
                return
            job.cancel()
            hint = (". Faceted surfaces slow the mesh. To simplify them: right-click the geometry file's row > Simplify "
                    "faceted surfaces" if getattr(getattr(self, "tree", None), "facets_offer", False) else "")
            failed(f"Its mesh took over {self.MEASURE_MESH_S:.0f} s{hint}")

        def one(data, job=job):
            key, rec = data
            if job is not getattr(self, "tier2_measure_job", None):
                return
            job._last_row = _time.time()
            if "error" in rec:
                say_failed([key], rec["error"])
            else:
                rec = dict(rec, per_f=float(rec["factor_s"]) * self.MEASURE_PER_F)
                self._t2_record_factor(rec)
            self._t2_measured = dict(measured(), **{key: rec})
            d = getattr(self, "tier2_dialog", None)
            if d is not None:
                d.set_measured(key, rec)
            if keys <= set(measured()) and not getattr(job, "_watchdog", False):
                job._watchdog = True                     # every row has its DOFs: the factorisations get a limit
                QTimer.singleShot(int(self.MEASURE_WATCHDOG_S * 1000), lambda job=job: watchdog(job))

        def watchdog(job):
            if job is not getattr(self, "tier2_measure_job", None) or job.done:
                return
            job.cancel()
            for k in keys:
                rec = measured().get(k) or {}
                if rec and "error" not in rec and not rec.get("factored") and not rec.get("skipped"):
                    rec = dict(rec, skipped=f"timing stopped after {self.MEASURE_WATCHDOG_S:.0f} s")
                    self._t2_measured = dict(measured(), **{k: rec})
                    d = getattr(self, "tier2_dialog", None)
                    if d is not None:
                        d.set_measured(k, rec)
            end(job=job)

        def end(*_, job=job):
            if job is getattr(self, "tier2_measure_job", None):
                self.tier2_measure_job = None
                d = getattr(self, "tier2_dialog", None)
                if d is not None:
                    d.set_measuring(False)

        def failed(text, job=job):
            d = getattr(self, "tier2_dialog", None)
            left = [j["key"] for j in todo if not measured().get(j["key"])]   # (a row meshed before the failure
            say_failed(left, text)                                             # keeps its values)
            for k in left:
                if d is not None:
                    d.set_measured(k, dict(error=text))
            end()
        job.partial.connect(one)
        job.finished.connect(end)
        job.failed.connect(failed)
        if dlg is not None:
            dlg.set_measuring(True)
        QTimer.singleShot(5000, mesh_watchdog)
        return job.start()

    def _t2_measure_stop(self):
        """The measurement stopped (the popup closed or re-planned): a row meshed but not yet timed keeps its
        extrapolated values, with the reason (the popup's tip; not measured again when it opens next)."""
        job = getattr(self, "tier2_measure_job", None)
        if job is not None and not job.done:
            job.cancel()
        self.tier2_measure_job = None
        meas = getattr(self, "_t2_measured", None) or {}
        for k, rec in list(meas.items()):
            if rec and "error" not in rec and not rec.get("factored") and not rec.get("skipped"):
                meas[k] = dict(rec, skipped="measuring stopped before the solve was timed")
        self._t2_measured = meas

    # ---- after Tier 1 assembled: the FEM in the background --------------------------------------------------
    def _tier2_before_show(self, model, cont) -> bool:
        """Start the FEM of the Tier 2 spaces not in the cache (only after a confirmed Run); cont() continues once
        it ended (done, failed or stopped). False: nothing to run, go on now."""
        if not any(T2.is_tier2(r) for r in model.regions.values()) or not getattr(self, "_tier2_allow", False):
            return False
        self._t2()
        groups, err = self._t2_model_groups(model)
        for g, text in err.items():
            self._tier2_failed[("group", g)] = text
        d, rule = self._t2_model_def(model)
        s2 = self._t2_run_s2()                           # B-323: the settings the run started with
        jobs = [j for j in self._t2_job_list(groups, self._t2_range(model), s2, rule=rule, definition=d)
                if self._t2_due(j["key"]) and j["key"] not in self._tier2_failed and len(j["f"])]
        self._tier2_allow = False
        if not jobs:
            return False
        if self.tier2_running():                         # (Run is refused while the FEM runs: never two jobs)
            self.work.message("Tier 2: an FEM is running. Stop it first.")
            return False
        from ..engine.medium import AIR
        from .jobs import tier2_job
        store = self._t2_store_dir()
        for j in jobs:                                   # sampled there if the field is above the memory cap; on
            j["points"] = self._t2_path_points(j["group"])   # disk (memmap) when a store path is given
            if s2.losses:                                # step 3: the spaces' losses with the lines' centrelines
                j["losses"] = T2.loss_spec(d, j["caps"], model, list(j["group"]))
            j["store"] = str(store / f"{j['key'][:20]}-{time.time_ns() % 10 ** 9}.npy")   # (a re-run's new field
            #                                              never writes into the file the shown one reads)
            j["mesh_dir"] = str(store / "meshes")
        self._t2_parallel_inputs(jobs)
        job = tier2_job(self.doc.path, d, jobs, s2, AIR, parent=self)
        self.tier2_job_, self._tier2_jobs, self._tier2_cont, self._tier2_t0 = job, jobs, cont, time.time()
        self.task_phase("tier2", getattr(self, "_t2_task_s", None))   # B-104: the same bar goes on from Tier 1
        self._t2_eta_start(jobs)
        job.progress.connect(self._tier2_progress)
        job.finished.connect(self._tier2_done)
        job.failed.connect(self._tier2_job_failed)
        self.work.message(f"Tier 2 started: {', '.join(j['name'] for j in jobs)}.")
        self.work.set_stage(7, None, "Tier 2 running...")
        self.st_main.setText("Tier 2: meshing")
        self.busy("Tier 2: meshing")
        job.start()
        return True

    # ---- the whole-interior run: its definition, store, popup, measurement ------------------------------------
    def _t2_run_def(self, t1settings):
        """(definition, rule) of a run with these Tier 1 settings: a whole-interior run's copy and "whole", else the
        window's definition and "space"."""
        w = getattr(t1settings, "whole_t2", None)
        if w is None or self.build is None:
            return self.definition, "space"
        return self._t2_whole_definition(), "whole"

    def _t2_model_def(self, model):
        """(definition, rule) an assembled model was made with (its run_info: rule "whole")."""
        info = getattr(model, "run_info", None) or {}
        if info.get("tier2_rule") != "whole" or self.build is None:
            return self.definition, "space"
        return self._t2_whole_definition(), "whole"

    def _t2_store_dir(self):
        """This session's folder for FEM field stores (memmap .npy) and pickled meshes: removed at exit (the open
        stores closed first, tier2_field.remove_session), a field's file when a new one replaces it. The folders of sessions that
        no longer run (a crash, a killed process) are deleted when the first one is made."""
        import atexit
        import os
        import tempfile
        from pathlib import Path
        from ..engine import tier2_field as T2F
        d = getattr(self, "_t2_store", None)
        if d is None:
            T2F.sweep_sessions()                         # (housekeeping, not a Log line)
            d = Path(tempfile.gettempdir()) / f"{T2F.SESSION_PREFIX}{os.getpid()}"
            self._t2_store = d
            atexit.register(T2F.remove_session, str(d))
        d.mkdir(parents=True, exist_ok=True)
        return d

    def tier2_running(self) -> bool:
        job = getattr(self, "tier2_job_", None)
        return job is not None and not job.done

    def _tier2_progress(self, text):
        """A worker line: "Tier 2 [k/n]: <component> <f> Hz (<r> s per frequency, ...)" (direct) or "... (reduced model,
        solve 2 of about 5, <t> s each, <s> s left)" (the reduced model: the worker's own time left) moves the bar; the
        remaining time is this component's (its measured rate for the frequencies left, or the reduced model's time
        left) plus the other components' (their popup measurement by their solver, else this rate), counted down live
        by the status bar's clock beside the bar (B-015). The status text says what runs, "Tier 2: Air 1, 128 of 406
        frequencies": the time left is shown once, by the bar. Other lines (the mesh checks) go to the Log."""
        m = re.match(r"Tier 2 \[(\d+)/(\d+)\]: (.*)", text)
        if m:
            k, n = int(m.group(1)), int(m.group(2))
            r = re.search(r"\(([\d.]+) s per frequency", text)
            rl = re.search(r", ([\d.]+) s left\)", text)
            if r:
                self._t2_eta_update(k, m.group(3), float(r.group(1)))
            elif rl and "in parallel," in text:              # FEM groups in parallel: the worker's own total
                self._t2_eta_total(float(rl.group(1)))
            elif rl:
                self._t2_eta_update(k, m.group(3), None, left=float(rl.group(1)))
            name = re.split(r":| \d+ Hz", m.group(3), maxsplit=1)[0]
            shown = f"Tier 2: {name}, {k} of {n} frequencies"
            self.st_main.setText(shown)
            self.busy(shown, (k, n))
            self.work.set_stage(7, None, shown)
        else:
            self.st_main.setText(text)
            self.work.message(text)                       # the mesh checks: in the Log

    @staticmethod
    def _t2_band(f) -> dict:
        return dict(f_lo=float(f[0]) if len(f) else 0.0, f_hi=float(f[-1]) if len(f) else 0.0)

    def _t2_group(self, mrec: dict, j: dict) -> dict | None:
        """Job j's run from its popup measurement (tier2.group_estimate, as the popup row counts it); None without."""
        if not mrec or not mrec.get("per_f") or "error" in mrec:
            return None
        lib = T2.lib_of(mrec)
        return T2.group_estimate(mrec, len(j["f"]), self._t2().solver, len(j["terminals"]),
                                 float(j.get("volume", 0.0)), rom=self._t2_rom(lib),
                                 free=getattr(self, "_t2_plan_free", None), terms=j.get("loss_terms"),
                                 **self._t2_band(j["f"]))

    def _t2_predicted(self, mrec: dict, j: dict) -> float | None:
        """Seconds of job j's sweep (after meshing) from its popup measurement, by the solver of this run
        (tier2.group_estimate); None without a measurement."""
        g = self._t2_group(mrec, j)
        return None if g is None else g["seconds"] - T2.run_mesh_seconds(mrec)

    def _t2_parallel_inputs(self, jobs):
        """What the worker needs to run the FEM groups in parallel (tier2.group_schedule): per job its predicted
        seconds ("est_s": meshing and sweep, from the popup's measurement) and peak memory ("mem": tier2.solver_memory
        less GROUP_MEMORY, each direct sweep process's factor added), and Settings > Parallel processes ("workers", 0:
        automatic). B-343: the popup's free memory ("free") and a measured job's mesh points, solver memory and basis
        ("dofs", "lu", "basis", "lib"), so the run checks its memory before the mesh, by the popup row's rule. B-353:
        "mesh_kept", the popup's mesh is in the memo for the run."""
        meas = getattr(self, "_t2_measured", {}) or {}
        workers = int(getattr(getattr(self, "tier1_settings", None), "workers", 0) or 0)
        free = getattr(self, "_t2_plan_free", None)
        for j in jobs:
            mrec = meas.get(j["key"]) or {}
            g = self._t2_group(mrec, j)
            if g is not None:
                lu = float(mrec.get("lu_bytes", 0) or 0)
                j["est_s"] = g["seconds"]
                j["mem"] = g["memory"] - T2.GROUP_MEMORY + lu * (g["processes"] - 1)   # each sweep process: a factor
                j.update(dofs=float(mrec.get("dofs", 0) or 0), lu=lu, basis=g["basis"] + g["check"],
                         lib=T2.lib_of(mrec), mesh_kept=bool(mrec.get("mesh_kept")))
            j["workers"] = workers
            j["free"] = free

    def _t2_eta_start(self, jobs):
        """The remaining-time state of a starting FEM run: per job its predicted sweep (the popup's measurement on this
        computer by the run's solver, when there was one), its measured direct rate and its meshing time."""
        meas = getattr(self, "_t2_measured", {}) or {}
        rows = []
        for j in jobs:
            mrec = meas.get(j["key"]) or {}
            rows.append(dict(name=j["name"], nf=len(j["f"]), rate=mrec.get("per_f"), mesh=T2.run_mesh_seconds(mrec),
                             est=self._t2_predicted(mrec, j), done=0))
        known = all(r["est"] is not None for r in rows)
        left = sum(r["mesh"] + r["est"] for r in rows) if known else None
        if known and len(jobs) > 1:                      # (groups in parallel: as the worker will schedule them)
            left = T2.group_schedule([r["mesh"] + r["est"] for r in rows], [j.get("mem", 0.0) for j in jobs],
                                     requested=max(int(j.get("workers", 0) or 0) for j in jobs))["seconds"]
        self._t2_eta = dict(rows=rows, left=left, t=time.time(), measured=known)
        self._t2_task_left()

    def _t2_eta_update(self, k, what, rate, left: float | None = None):
        """After a frequency (direct: the component's measured rate so far, the frequencies left) or a factorisation
        of the reduced model (its own time left): this component's time left plus the later components' predicted
        sweeps (else at this rate) and meshing."""
        eta = getattr(self, "_t2_eta", None)
        if eta is None:
            return
        base = 0
        cur = None
        for r in eta["rows"]:
            if what.startswith(r["name"] + " ") and base < k <= base + r["nf"]:
                cur = r
                r["done"] = k - base
                if rate is not None:
                    r["rate"] = rate
            elif base + r["nf"] < k:
                r["done"] = r["nf"]
            base += r["nf"]
        if cur is None:
            return
        total = 0.0
        after = False
        for r in eta["rows"]:
            if r is cur:
                total += left if left is not None else (r["nf"] - r["done"]) * rate
                after = True
            elif after:
                total += r["mesh"] + (r["est"] if r.get("est") is not None else r["nf"] * (r["rate"] or rate or 0.0))
        eta.update(left=total, t=time.time(), measured=True)
        self._t2_task_left()

    def _t2_eta_total(self, left: float):
        """FEM groups in parallel (tier2._run_parallel): the worker's time left for the whole FEM."""
        eta = getattr(self, "_t2_eta", None)
        if eta is None:
            return
        eta.update(left=float(left), t=time.time(), measured=True)
        self._t2_task_left()

    def _t2_task_left(self):
        """The FEM's own time left (its measured rates) into the task's bar (B-104), when known."""
        eta, task = getattr(self, "_t2_eta", None), getattr(self, "_task", None)
        if eta is not None and task is not None and eta.get("left") is not None and task.cur == "tier2":
            task.left(eta["left"], eta["t"])

    def _t2_left(self):
        """Seconds left of the running FEM (counted down since the last update), or None while unknown."""
        eta = getattr(self, "_t2_eta", None)
        if eta is None or eta.get("left") is None or not self.tier2_running():
            return None
        return max(eta["left"] - (time.time() - eta["t"]), 0.0)

    def _tier2_end(self):
        self.tier2_job_ = None
        self._t2_eta = None
        self.busy(None)
        cont, self._tier2_cont = getattr(self, "_tier2_cont", None), None
        self._units_cache = None
        if cont is not None:
            cont()

    def _t2_fallback(self, jobs) -> str:
        """"Air 2 + Air 3 as Tier 1 line" for the jobs, from the assembled model."""
        m = self.tier1_model
        return ", ".join(f"{j['name']} as {T2.fallback_text(m, j['group']) if m is not None else 'Tier 1'}"
                         for j in jobs)

    def _t2_path_points(self, group):
        """The paths' centreline points (m, densified as the 3D field draws them) in the group's spaces, or None."""
        try:
            from .field_view import _dense
            from .viewer import net_pieces
            net = getattr(self.paths, "network", None) if self.paths is not None else None
            pcs = net_pieces(self.paths, self.build) if net else None
            pts = [_dense(pc["points"]) for pl in (pcs or []) for pc in pl if pc["space"] in group]
            if not pts and self.paths is not None:
                for n in group:
                    s = self.paths.spaces.get(n)
                    pts += [_dense(np.asarray(pl, float)) for pl in (s.polylines if s is not None else [])]
            pts = [p for p in pts if len(p)]
            return np.concatenate(pts) if pts else None
        except Exception:                                # noqa: BLE001 - no points: the field is kept whole or not
            return None

    def _t2_keep_field(self, key, rec, name):
        """The FEM field of a new record into this session's fields (never the project); the oldest other fields
        dropped above the cap. Logged when the field is not kept."""
        from ..engine.tier2_field import FIELD_CAP, FemField
        fld = rec.pop("field", None)
        note = rec.pop("field_note", "")
        if key in self.tier2_fields:                     # replaced under the same key: its disk store goes (not
            old = self.tier2_fields.pop(key)             # when the new field was written to the same file)
            if (old.data.get("path") is None or old.data.get("path") != (fld or {}).get("path")):
                self._t2_drop_fields({key: old})
            else:
                old.close()
        if fld is None:
            if note:
                self.work.message(f"Tier 2: the 3D field shows Tier 1 in {name}. FEM field not kept: {note}.")
            return
        self.tier2_fields[key] = FemField(fld)
        keep = {j["key"] for j in getattr(self, "_tier2_jobs", [])}
        if hasattr(self, "analyses"):                    # the Analysis tab's memory budget: the field shown least
            self.analyses.fit_budget(keep)               # recently goes first, a saved analysis's to disk first
        else:
            for k in list(self.tier2_fields):
                if sum(f.nbytes for f in self.tier2_fields.values()) <= FIELD_CAP:
                    break
                if k not in keep:                        # (a disk store: closed, its file goes too)
                    self._t2_drop_fields({k: self.tier2_fields.pop(k)})
        if fld.get("mode") == "points":
            self.work.message(f"Tier 2: the FEM field of {name} is kept at {len(fld['X'])} path points only. The whole "
                              "field is above the memory limit.")

    def _line_fem(self, ln, i, fl):
        """The Line tab's values of a Tier 2 line from its FEM field (field_view.line_fem), or None."""
        from .field_view import line_fem
        return line_fem(self, ln, i, fl)

    def _fem_line(self, ln, i, make=True):
        """The Line tab of a line space the FEM covers over the whole run, no Tier 1 line (field_view.fem_line, B-337).
        make False: None when its centreline is not made yet (B-347)."""
        from .field_view import fem_line
        return fem_line(self, ln, i, make)

    def _t2_drop_fields(self, fields=None):
        """Close and delete the disk stores of FemFields being dropped (all of this session's by default): a new or
        opened project, a field replaced under its key. A file still in use is deleted at exit."""
        from ..engine.tier2_field import remove_store
        drop = list((getattr(self, "tier2_fields", {}) if fields is None else fields).values())
        fv = getattr(self, "field", None)
        if fv is not None and hasattr(fv, "slice") and drop:   # the section plot lets go of them first (cuts, modes,
            fv.slice.fields_dropped(drop)                # the drawn plot); it is drawn anew and says so
        for fld in drop:
            if not remove_store(fld):
                self.work.message("Tier 2: an FEM field file is still in use. It is deleted at exit.")

    def _tier2_done(self, out):
        dt = time.time() - getattr(self, "_tier2_t0", time.time())
        bad = []
        for j in self._tier2_jobs:
            rec = out.get(j["key"])
            if rec is None or "error" in rec:
                text = (rec or {}).get("error", "no result")
                self._tier2_failed[j["key"]] = text
                bad.append(text if (rec or {}).get("named") else f"{j['name']}: {text}")   # (B-343: names itself)
                continue
            self._t2_keep_field(j["key"], rec, j["name"])
            self.tier2_cache[j["key"]] = rec
            self._tier2_fresh = getattr(self, "_tier2_fresh", set()) | {j["key"]}
            mrec = (getattr(self, "_t2_measured", {}) or {}).get(j["key"]) or {}
            pred = (getattr(self, "_t2_row_s", None) or {}).get(j["key"])   # B-332: the popup row's own time
            if pred is None:
                g = self._t2_group(mrec, j)
                pred = None if g is None else g["seconds"]
            self.work.message(f"Tier 2: {j['name']} solved in {rec['seconds']:.0f} s, {rec['ndof']:,} mesh points."
                              + (f" Est. time was {pred:.0f} s." if pred is not None else ""))
            if rec.get("h_asked"):                       # B-315: the auto size coarsened on the measured mesh
                cap = int(rec.get("cap", T2.POINTS_CAP))
                self.work.message(f"{j['name']} meshed at {rec['h'] * 1e3:.0f} mm to stay under {cap:,} mesh points."
                                  if rec["ndof"] <= cap else
                                  f"{j['name']} meshed at {rec['h'] * 1e3:.0f} mm, the largest auto size.")
        failed = [j for j in self._tier2_jobs if j["key"] in self._tier2_failed]
        done = [j for j in self._tier2_jobs if j["key"] in self.tier2_cache and j["key"] not in self._tier2_failed]
        self._t2_record_rates([self.tier2_cache[j["key"]] for j in done])
        meas = getattr(self, "_t2_measured", {}) or {}
        from ..engine.compute import cores as run_cores   # B-332: the run's cores, each group's share of them
        req = max((int(j.get("workers", 0) or 0) for j in done), default=0)
        self._t2_record_rom([(self.tier2_cache[j["key"]], meas.get(j["key"])) for j in done], run_cores(req))
        self._t2_finished_s = None
        kept = bool(bad) and self._t2_keep_last()        # B-228: as Stop, the last result stays shown
        if kept:
            self.work.message(f"Tier 2 failed for {', '.join(j['name'] for j in failed)}. The last result stays shown.")
        elif bad:
            self.work.message(f"Tier 2 finished in {dt:.0f} s. Shown instead: {self._t2_fallback(failed)}.")
        else:                                            # B-325: the time closes the 'Tier 2 used' line. B-367:
            self._t2_finished_s = dt                     # one group too, the total with the FEM's start
        if bad:
            self._inform("Tier 2", "FEM failed.\n" + "\n".join(bad) + ("\nThe last result stays shown." if kept else
                                                                         "\nThese spaces run as Tier 1."))
        self._tier2_end()

    def _tier2_job_failed(self, text):
        for j in self._tier2_jobs:
            self._tier2_failed[j["key"]] = text
        if self._t2_keep_last():                         # B-228: as Stop, the last result stays shown
            self.work.message(f"{errors.failed('Tier 2', text).rstrip('.')}. The last result stays shown.")
            self._inform("Tier 2", errors.failed("FEM", text) + "\nThe last result stays shown.")
        else:
            self.work.message(f"{errors.failed('Tier 2', text).rstrip('.')}. Shown instead: "
                              f"{self._t2_fallback(self._tier2_jobs)}.")
            self._inform("Tier 2", errors.failed("FEM", text) + "\nThe spaces run as Tier 1.")
        self._tier2_end()

    def _tier2_stop(self, resume: bool = True) -> bool:
        """Stop: the running FEM ends, its spaces run as Tier 1 (stated); with resume the results then show
        (Stop pressed), without (another model opened) nothing follows."""
        job = getattr(self, "tier2_job_", None)
        if job is None or job.done:
            return False
        job.cancel()
        for j in self._tier2_jobs:
            self._tier2_failed[j["key"]] = "stopped"
        if resume and self._t2_keep_last():
            self.work.message("Tier 2 stopped. The last result stays shown.")
        else:
            self.work.message(f"Tier 2 stopped. Shown instead: {self._t2_fallback(self._tier2_jobs)}.")
        self.st_main.setText("Tier 2 stopped")
        if not resume:
            self._tier2_cont = None
        self._tier2_end()
        return True

    # ---- the settings of the shown result ------------------------------------------------------------------
    def _t2_keep_last(self) -> bool:
        """Analysis > Tier 2 stopped or failed: the last result stays shown (B-189 Stop, B-228 a failure). Its spaces
        have no Tier 1 line, a fallback would show them as plain chambers. False when there is none to keep."""
        prev = getattr(self, "_shown_t1", None)
        res = getattr(self, "results", None)
        whole = (getattr(self.tier1_model, "run_info", None) or {}).get("tier2_rule") == "whole"
        if not (whole and prev is not None and prev[0] is not None and res is not None and res.result is not None):
            return False
        self.tier1_model, self.tier1_key, self.run_settings = prev
        self._tier2_cont = self._t2_run = None
        return True

    def _t2_shown_settings(self):
        """The Tier 2 settings of the last Run (its FEM records are what the shown result uses); a settings change
        waits for the next Run (no silent switch to Tier 1 for a cache key without a record)."""
        return getattr(self, "_t2_shown", None) or self._t2()

    def _t2_run_started(self):
        """A Run past the confirmation: the current Tier 2 settings become the shown ones; fallbacks logged anew. What
        the run is made with waits for its result (_t2_run_shown): a run cancelled later changes nothing."""
        from dataclasses import replace
        self._t2_shown = replace(self._t2())
        self._tier2_said = set()
        self._run_inputs_pending = self._t2_inputs()
        self._t2_run = dict(s2=self._t2_shown, inputs=self._run_inputs_pending)   # B-323: kept on the run

    def _t2_run_own(self):
        """B-323: the run's result shown, by the settings it started with. An analysis shown while the run went
        (analysis_tab._adopt, _model_made) set the shown settings and inputs to its own."""
        run = getattr(self, "_t2_run", None)
        if run is not None:
            self._t2_shown, self._run_inputs_pending = run["s2"], run["inputs"]

    def _t2_run_s2(self):
        """The Tier 2 settings of the run going on, else the current ones."""
        run = getattr(self, "_t2_run", None)
        return run["s2"] if run is not None else self._t2()

    def _t2_inputs(self) -> dict:
        """What a result is made with besides the definition: the Tier 1 settings (not the processes or the mirror
        images: the same result) and the Tier 2 settings."""
        return dict(t1=t1_inputs(self.tier1_settings.__dict__), t2=dict(self._t2().__dict__))

    def _t2_run_shown(self):
        """A run's result is shown (Tier 1 done or reused, after its FEM): its inputs are the shown result's; the
        results header says whether they still match (_t2_mark_stale)."""
        self._t2_run = None                              # (B-323: the run is shown)
        if getattr(self, "_run_inputs_pending", None) is not None:
            self._run_inputs, self._run_inputs_pending = self._run_inputs_pending, None
            res = getattr(self, "results", None)         # the Analysis tab's row keeps them: a row shown later is
            if res is not None and res.result is not None:   # judged by its own run's settings
                import copy
                res.meta.setdefault("analysis", {})["inputs"] = copy.deepcopy(self._run_inputs)
        self._t2_mark_stale()

    def _results_match(self, whole_run: bool = False) -> bool:
        """B-116: the results shown are the last run's and match the current model and settings: not out of date, made
        from this definition, the Tier 1 settings of their run and, with a Tier 2 FEM, its Tier 2 settings (the solver
        too); no FEM group fell back to Tier 1 by a failure or Stop. whole_run: an Analysis > Tier 2 run about to start
        (its popup): the shown result must be one of Analysis > Tier 2."""
        m, res = getattr(self, "tier1_model", None), getattr(self, "results", None)
        inp = getattr(self, "_run_inputs", None)
        if m is None or res is None or res.result is None or res.meta.get("stale") or inp is None:
            return False
        rd = getattr(self, "_result_definition", None)
        if rd is None or rd.to_json() != self.definition.to_json():
            return False
        cur = self._t2_inputs()
        whole = self._t2_shown_whole()
        if cur["t1"] != t1_inputs(inp.get("t1")) or (whole_run and not whole):
            return False
        if any(T2.is_tier2(r) for r in m.regions.values()):
            if cur["t2"] != T2.Tier2Settings.from_dict(inp["t2"]).to_dict():   # (stored before a field: its default)
                return False
            st = getattr(m, "tier2", None)
            if any(t != T2.NO_OPENING for t in ((getattr(st, "reasons", None) or {}) if st is not None else {}).values()):
                return False
        return True

    def _t2_fem_whole(self, t1settings):
        """The run's Tier 1 settings with fem_whole (R3, B-189): the Tier 2 spaces whose cached FEM covers the whole
        Tier 1 range get no Tier 1 line, only their network (tier1.fem_covered)."""
        from dataclasses import replace
        if self.build is None or getattr(t1settings, "whole_t2", None) is not None:   # (a whole run: every space)
            return t1settings
        d, rule = self._t2_run_def(t1settings)
        groups, _ = self._t2_build_groups(d)
        whole = []
        for j in self._t2_job_list(groups, t1settings, rule=rule, definition=d):
            rec = self.tier2_cache.get(j["key"])
            if rec is None or not len(rec["f"]) or rec.get("complete") is False:
                continue
            top = float(rec.get("top") or rec["f"][-1])  # (B-066: an edge band below Tier 1's top uses the line)
            if rec["f"][0] <= t1settings.fmin * (1 + 1e-9) and top >= t1settings.fmax * (1 - 1e-9):
                whole += [sorted(c) for c in j["caps"]]
        return replace(t1settings, fem_whole=sorted(whole)) if whole else t1settings

    def _t2_pending(self) -> bool:
        """The Tier 2 settings (the solver too, B-116) changed since the Run whose result is shown, and that result has
        Tier 2 spaces. Run reuses a stored FEM whose key did not change."""
        m = getattr(self, "tier1_model", None)
        shown = getattr(self, "_t2_shown", None)
        if m is None or shown is None or not any(T2.is_tier2(r) for r in m.regions.values()):
            return False
        return shown != self._t2()

    MATCH = "Results match the current model and settings."   # B-116: beside Run while it is so (the popup)
    MATCH_SHORT = "Up to date"           # ... the results header: the label keeps its room, MATCH in the tooltip

    def _t2_mark_stale(self):
        """The results header (B-116): MATCH beside Run while the results shown match the model and the settings; out
        of date when the settings changed since their run: the shown result is kept, Run updates it. A definition
        change marks them out of date elsewhere (window_analysis._tier1_follow). Since 7.12 "match" is the shown
        row's green tick in the Analysis tab (analysis_tab.AnalysisController.why_not), also with no model after an
        open; a result without a row is judged as before (_results_match)."""
        res = getattr(self, "results", None)
        if res is None or res.result is None:
            return
        a = getattr(self, "analyses", None)
        sh = a.shown_entry() if a is not None else None
        if sh is None:
            if getattr(self, "tier1_model", None) is None:
                return
            inp = getattr(self, "_run_inputs", None)

            def match():                                 # (an out-of-date line set by the settings: judged without)
                st = res.meta.pop("stale", None)
                try:
                    return self._results_match()
                finally:
                    if st is not None:
                        res.meta["stale"] = st
            why = "" if match() else "t2" if self._t2_pending() else "t1" if inp is not None and \
                self._t2_inputs()["t1"] != t1_inputs(inp.get("t1")) else "other"
        else:
            why = a.why_not(sh)
            match = lambda: a.up_to_date(sh)             # noqa: E731
        try:
            self._t2_mark_by(res, why, match, sh)
        finally:
            if a is not None:
                a.refresh()                              # the ticks and the header together

    def _t2_mark_by(self, res, why, match, sh):
        if res.meta.get("stale"):                        # out of date by a settings change only: the settings set
            if not res.meta.get("stale_settings"):       # back, the result matches again
                return
            if match():
                res.set_result(res.result, {k: v for k, v in res.meta.items() if k not in ("stale", "stale_settings")})
                res.set_match(self.MATCH_SHORT, self.MATCH)
            return
        if match():
            res.set_match(self.MATCH_SHORT, self.MATCH)
            return
        res.set_match("")
        whole = self._t2_shown_whole() if sh is None else (sh["meta"].get("analysis") or {}).get("kind") == "whole"
        if why == "t2" and (sh is not None or self._t2_pending()):
            if whole:
                res.set_stale("Tier 2 settings changed. Run Analysis > Tier 2 to update.",
                              f"Shown: the last FEM of all air spaces. Analysis > Tier 2 solves {_t2_text(self._t2())}")
            else:
                res.set_stale("Tier 2 settings changed. Run to update.",
                              f"Shown: the last run's FEM. Run solves {_t2_text(self._t2())}")
        elif why == "t1":
            res.set_stale("Settings changed. Run to update.",
                          "Simulation settings > Tier 1 changed since this run. Run to update the results.")
        if res.meta.get("stale"):
            res.meta["stale_settings"] = True

    def _t2_shown_whole(self) -> bool:
        """The shown result is a whole-interior Tier 2 run (Analysis > Tier 2)."""
        m = getattr(self, "tier1_model", None)
        return m is not None and (getattr(m, "run_info", None) or {}).get("tier2_rule") == "whole"

    def _tier2_settings_changed(self, old):
        """Settings > Tier 2 changed (OK): the shown result stays as it is, the header says it is out of date
        (_t2_mark_stale); nothing solved until Run. No Log line: the user made the change (B-127)."""
        return None

    # ---- the model's N-ports -----------------------------------------------------------------------------
    def _tier2_attach(self, model) -> None:
        """Put the cached N-ports (or the fallback) on the model before it is solved; Log each fallback once."""
        if not any(T2.is_tier2(r) for r in model.regions.values()):
            return
        self._t2()
        groups, err = self._t2_model_groups(model)
        records, reasons = {}, {g: t for g, t in err.items()}
        model.tier2_keys = {}                            # group -> cache key: computed in this run or reused
        d, rule = self._t2_model_def(model)
        for j in self._t2_job_list(groups, self._t2_range(model), self._t2_shown_settings(), rule=rule, definition=d):
            rec = self.tier2_cache.get(j["key"])
            records[j["group"]] = rec
            model.tier2_keys[j["group"]] = j["key"]
            if rec is None:
                reasons[j["group"]] = "Tier 2 range empty, f min not below f max" if not len(j["f"]) else \
                    self._tier2_failed.get(j["key"], "not solved for these settings yet")
        ids = {g: id(r) for g, r in records.items()}
        if T2.attach(model, records, reasons) or getattr(model, "_t2_record_ids", None) != ids:
            self._units_cache = None                     # (new FEM records on the same grid: solved again)
        model._t2_record_ids = ids
        said = getattr(self, "_tier2_said", set())
        by = {}                                          # B-364: the groups with one fallback and reason in one line
        for g, text in reasons.items():
            by.setdefault((T2.fallback_text(model, g), str(text).rstrip(".")), []).append(T2.group_name(g))
        from ..engine.definition import names_text
        for (fb, text), names in by.items():
            line = f"Tier 2: {names_text(names)} shown as {fb}. Reason: {text}."
            if line not in said:
                self.work.message(line)
                said.add(line)
        self._tier2_said = said
        if getattr(self.tree, "tier2_fallback", None) != self._tier2_fallbacks() \
                or getattr(self.tree, "tier2_ranges", None) != self._tier2_space_ranges(model):
            self._refresh()                              # the tree says what runs: Tier 2 or its Tier 1 fallback

    @staticmethod
    def _tier2_used(model) -> list[dict]:
        """The Tier 2 groups whose FEM the model uses: [{group, lo, hi, whole, outside, rec, key}]; whole: the FEM
        covers the Tier 1 range, else outside is what runs beyond it ("Tier 1 line")."""
        st = getattr(model, "tier2", None) if model is not None else None
        if st is None:
            return []
        f1 = st.f1 if st.f1 is not None else getattr(model, "f", None)
        keys = getattr(model, "tier2_keys", {}) or {}
        out = []
        for g, r in st.records.items():
            if r is None or not len(r["f"]):
                continue
            lo, hi = float(r["f"][0]), float(r.get("top") or r["f"][-1])   # (B-066: the range set, not its edge band)
            whole = bool(f1 is not None and len(f1) and lo <= f1[0] * (1 + 1e-9) and hi >= f1[-1] * (1 - 1e-9))
            out.append(dict(group=tuple(g), lo=lo, hi=hi, whole=whole, rec=r, key=keys.get(g),
                            outside="" if whole else T2.fallback_text(model, g)))
        return out

    @staticmethod
    def _t2_range_text(u: dict) -> str:
        return f"{u['lo']:.0f}-{u['hi']:.0f} Hz" + ("" if u["whole"] else f", {u['outside']} outside")

    def _tier2_label(self, model) -> str:
        """' · Tier 2: Air 1, Air 2 10-500 Hz' (groups with the same range together); a whole-interior run:
        ' · Tier 2: all air spaces lo-hi Hz' (', n FEM groups as Tier 1' when some fell back)."""
        if self._t2_model_def(model)[1] == "whole":
            used = self._tier2_used(model)
            n = len(getattr(getattr(model, "tier2", None), "records", {}) or {})
            if not used:
                return " · Tier 2: not used" if n else ""
            k = len(used)
            lo, hi = min(u["lo"] for u in used), max(u["hi"] for u in used)
            return (f" · Tier 2: all air spaces {lo:.0f}-{hi:.0f} Hz"
                    + (f", {n - k} FEM group{'s' if n - k != 1 else ''} as Tier 1" if n > k else ""))
        same = {}
        for u in self._tier2_used(model):
            same.setdefault(self._t2_range_text(u), []).append(T2.group_name(u["group"]))
        return (" · Tier 2: " + " and ".join(f"{', '.join(n)} {t}" for t, n in same.items())) if same else ""

    def _t2_result_label(self, model, env: str, f) -> tuple[str, str]:
        """(label, tooltip) of the results header. A whole-interior run whose FEM ran leads with Tier 2 (B-118: it read
        'Tier 1 · coarse mesh · full space · 10-500 Hz · Tier 2: all air s...'): 'Tier 2: all air spaces 10-500 Hz ·
        full space', or '... · Tier 1 outside' when the run's range is wider than the FEM's: short enough for the
        header beside the controls (about 50 characters); the whole text in the tooltip. Otherwise 'Tier 1 · full
        space · 10-500 Hz' and the per-space Tier 2 part. One line mesh: not named."""
        lo1, hi1 = float(f[0]), float(f[-1])
        base = f"Tier 1 · {env} · {lo1:g}-{hi1:g} Hz"
        used = self._tier2_used(model)
        if self._t2_model_def(model)[1] != "whole" or not used:
            label = base + self._tier2_label(model)
            return label, label
        n = len(getattr(getattr(model, "tier2", None), "records", {}) or {})
        k = len(used)
        lo, hi = min(u["lo"] for u in used), max(u["hi"] for u in used)
        outside = lo > lo1 * (1 + 1e-9) or hi < hi1 * (1 - 1e-9)
        fell = f" · {n - k} FEM group{'s' if n - k != 1 else ''} as Tier 1" if n > k else ""
        label = f"Tier 2: all air spaces {lo:.0f}-{hi:.0f} Hz · " + ("Tier 1 outside" if outside else env) + fell
        tip = (f"Tier 2: the FEM of all air spaces, {lo:.0f}-{hi:.0f} Hz, {k} FEM group{'s' if k != 1 else ''}."
               + (f" Tier 1 from {lo1:g} to {hi1:g} Hz outside it." if outside else "")
               + f" The radiation is Tier 1, {env}."
               + (f" {n - k} FEM group{'s' if n - k != 1 else ''} as Tier 1." if n > k else ""))
        return label, tip

    T2_STAGE = 10                                        # the Workflow table's "Tier 2  FEM" row

    def _tier2_stage(self, model):
        """The Workflow table's Tier 2 row after a run (B-068): shown once a Tier 2 result exists; the spaces the FEM
        solved, its range and DOFs (a whole-interior run says so); "not used" when this run used none."""
        used = self._tier2_used(model)
        tbl, row = self.work.stages, self.T2_STAGE
        if not used and tbl.item(row, 1).text() == "waiting":   # B-279: waiting until a run uses the FEM
            return
        steps = (row, row + 1, row + 2)                  # B-193: the FEM, its mesh, its solve
        k = sum(not tbl.isRowHidden(i) for i in range(row)) + 1   # numbered after the stages shown
        for j, (i, name) in enumerate(zip(steps, ("Tier 2  FEM", "Tier 2  mesh", "Tier 2  solve"))):
            tbl.item(i, 0).setText(f"{k + j}  {name}")
        if not used:
            self.work.set_stage(row, None, "Not used. This run is Tier 1 only.")
            for i in steps[1:]:
                self.work.set_stage(i, None, "Not used")
            return
        self._tier2_steps(used, steps[1:])
        whole = self._t2_model_def(model)[1] == "whole"
        dofs = sum(int(u["rec"].get("ndof", 0) or 0) for u in used)
        txt = ("All air spaces: " if whole else "") + " · ".join(
            f"{', '.join(u['group'])} {self._t2_range_text(u)}" for u in used) + f" · {dofs:,} mesh points"
        detail = "\n".join(f"{T2.group_name(u['group'])}: FEM {self._t2_range_text(u)}, {u['rec'].get('ndof', 0):,} "
                           f"mesh points, {u['rec'].get('tets', 0):,} elements" for u in used)
        if whole:
            detail += "\nRun by Analysis > Tier 2. The models set per space are unchanged."
        self.work.set_stage(row, True, txt, detail)

    def _tier2_steps(self, used, rows):
        """B-193 (the user, 25.11 and 27.11): the Workflow rows of the Tier 2 steps after a run: the mesh (mesh points,
        elements, quality) and the solve (solver, frequencies, time; a stored result reused says so)."""
        from .window_analysis import _duration
        recs = [u["rec"] for u in used]
        pts = sum(int(r.get("ndof", 0) or 0) for r in recs)
        els = sum(int(r.get("tets", 0) or 0) for r in recs)
        q = {"High" if int(r.get("order", 2) or 2) == 2 else "Draft" for r in recs}
        self.work.set_stage(rows[0], True, f"{pts:,} mesh points, {els:,} elements · {' / '.join(sorted(q))}",
                            "\n".join(f"{T2.group_name(u['group'])}: {u['rec'].get('ndof', 0):,} mesh points, "
                                      f"{u['rec'].get('tets', 0):,} elements" for u in used))
        how = {"Reduced model" if r.get("method") == "reduced" else "Direct" for r in recs}
        nf = max(len(r.get("f", ())) for r in recs)
        secs = sum(float(r.get("sweep_s", 0.0) or 0.0) for r in recs)
        fresh = getattr(self, "_tier2_fresh", set())
        stored = all(u["key"] is not None and u["key"] not in fresh for u in used)
        txt = f"{' / '.join(sorted(how))} · {nf} frequencies · " + ("stored result" if stored else f"{secs:.1f} s" if secs < 10 else _duration(secs))
        self.work.set_stage(rows[1], True, txt, "\n".join(
            f"{T2.group_name(u['group'])}: {len(u['rec'].get('f', ()))} frequencies, "
            f"{float(u['rec'].get('sweep_s', 0.0) or 0.0):.1f} s" for u in used))

    def _tier2_space_ranges(self, model) -> dict:
        """{air space: (lo, hi, text, lossy)} of the spaces solved by the FEM, text e.g. '10-500 Hz', lossy: the FEM
        record with losses (step 3; the tree: 'FEM, lossy')."""
        return {n: (u["lo"], u["hi"], self._t2_range_text(u), bool(u["rec"].get("lossy")))
                for u in self._tier2_used(model) for n in u["group"]}

    def _tier2_log_used(self, model):
        """One Log line per run: which spaces the FEM solved, the range and DOFs, computed or reused. Called once
        per run's result: the results header is told whether it matches the settings (_t2_run_shown)."""
        self._t2_run_shown()
        used = self._tier2_used(model)
        fresh = getattr(self, "_tier2_fresh", set())
        self._tier2_fresh = set()
        if not used:
            return
        reused = [u for u in used if u["key"] is not None and u["key"] not in fresh]
        if not reused:
            tail = ""
        elif len(reused) == len(used):
            tail = f" Stored result{'s' if len(reused) != 1 else ''} reused."
        else:
            tail = f" Stored result reused for {', '.join(T2.group_name(u['group']) for u in reused)}."
        done, self._t2_finished_s = getattr(self, "_t2_finished_s", None), None
        self.work.message("Tier 2 used: " + " · ".join(   # B-325: a group solved in this run has its mesh points in
            f"{T2.group_name(u['group'])} {self._t2_range_text(u)}"   # its "solved in" line: each fact once
            + ("" if u["key"] in fresh else f", {u['rec'].get('ndof', 0):,} mesh points") for u in used) + "." + tail
            + (f" Finished in {done:.0f} s." if done is not None else ""))

    def _tier2_notes(self, model):
        import re
        for t in getattr(model, "tier2_notes", None) or []:
            if re.search(r": FEM \d+-\d+ Hz, .* outside$", t):   # the range and the model outside it: in the
                continue                                          # 'Tier 2 used' line already (each fact once)
            if re.search(r": FEM with ", t):             # B-325: the losses applied are the popup's, not a Log line
                continue                                 # per group
            line = t if t.endswith(".") else t + "."      # each note names its air spaces and the FEM
            if line not in getattr(self, "_tier2_said", set()):
                self.work.message(line)
                self._tier2_said = getattr(self, "_tier2_said", set()) | {line}

    # ---- self-check ------------------------------------------------------------------------------------------
    def tier2_self_check(self, *_):
        """One-frequency FEM of a test box in a worker process: the result in the Log (a failure also as a popup)."""
        from .jobs import tier2_check_job
        job = tier2_check_job(parent=self)
        self.tier2_check_job_ = job
        self.busy("Tier 2 self-check")
        self.st_main.setText("Tier 2 self-check")

        def done(res):
            ok, text = res
            self.busy(None)
            self.st_main.setText("Ready")
            self.work.message(text)
            if not ok:
                self._inform("Tier 2", text)

        def failed(text):
            self.busy(None)
            self.st_main.setText("Ready")
            self.work.message(errors.failed("Tier 2 self-check", text))
            self._inform("Tier 2", errors.failed("Self-check", text))
        job.finished.connect(done)
        job.failed.connect(failed)
        return job.start()

    # ---- project file ------------------------------------------------------------------------------------
    def _tier2_to_project(self, project):
        self._t2()
        project.settings["tier2"] = self.tier2_settings.to_dict()
        project.settings.pop("tier2_run", None)          # (the ports as Tier 1 lines: removed 28.11)
        if self.tier2_cache:
            project.save_tier2(self.tier2_cache)

    def _tier2_reset(self):
        global _SWEPT
        if not _SWEPT:                                   # once per process: the folders of sessions that crashed or
            _SWEPT = True                                # were killed (tier2_field.sweep_sessions)
            from ..engine.tier2_field import sweep_sessions
            sweep_sessions()
        self._t2_drop_fields()                           # (their disk stores closed and deleted)
        self.tier2_settings, self.tier2_cache, self.tier2_fields = T2.Tier2Settings(), {}, {}
        self._tier2_failed, self._tier2_said, self._t2_shown = {}, set(), None
        self._t2_measured = {}
        self._run_inputs = self._run_inputs_pending = None
        self._t2_run = None

    def _tier2_from_project(self, project):
        stored = (project.settings or {}).get("tier2")
        self.tier2_settings = T2.Tier2Settings.from_dict(stored)
        if isinstance(stored, dict) and "losses" not in stored:   # B-114: saved before Tier 2 losses existed: its
            from dataclasses import replace                        # stored FEM results are lossless; they stay valid
            self.tier2_settings = replace(self.tier2_settings, losses=False)
            self.work.message("Tier 2 losses are off. This project was saved before they existed. "
                              "Switch them on in Simulation settings > Tier 2.")
        rule = isinstance(stored, dict) and "mesh_rule" not in stored and not self.tier2_settings.h
        if rule:                                         # B-315: saved before the finer auto mesh. The project runs on
            from dataclasses import replace              # it from now. Its stored results keep their own keys
            self.tier2_settings = replace(self.tier2_settings, mesh_rule=T2.MESH_RULE)
        self._t2_measured = {}
        self.tier2_cache = project.load_tier2()
        self._t2_drop_fields()                           # the previous project's fields: stores closed and deleted
        self.tier2_fields = {}                           # (a saved one is read when its analysis is shown)
        self._tier2_failed, self._tier2_said, self._t2_shown = {}, set(), None
        self._run_inputs = self._run_inputs_pending = None
        self._t2_run = None
        if self.tier2_cache:
            n = len(self.tier2_cache)
            self.work.message(f"Tier 2: {n} FEM result{'s' if n != 1 else ''} loaded with the project.")
        if rule:
            self.work.message("Tier 2 auto mesh size is now a third of before."
                              + (" Runs do not reuse FEM results of the old size." if self.tier2_cache else ""))

