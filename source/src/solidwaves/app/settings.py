"""Per-user settings (File > Settings): the defaults, reading and writing the settings file, and applying them to
the window. The file is the one SolidWaves already keeps (recent projects, edge pick); unknown keys are kept."""
from __future__ import annotations

import json
from pathlib import Path

DEFAULTS = {
    # Appearance
    "theme": "dark", "scale": 1.0, "view_bg": "gradient", "path_thick": 25, "edge_px": 6, "origin": True,
    # Air
    "air_local": False, "air_T": 20.0, "air_alt": 0.0, "air_rh": 50.0,
    # Results
    "markers": True, "max_spl": False, "acc_band": True, "tabs_hidden": [], "tabs_order": [],
    # Tier 2: memory for the 3D fields of the analyses, MB; 0 automatic (a quarter of the free memory, at most 2 GB)
    "field_budget_mb": 0.0,
    # Tier 2: the memory cap, the largest share of the free memory a run may take, %; 0 Auto (75 %, compute.MEMORY_SHARE)
    "memory_cap": 0.0,
    # Geometry
    "replace_geometry": True, "watch_step": False, "tol_mm": 25.0, "tol_area": 50.0, "tol_deg": 5.0,
    # Colours: {item: "#rrggbb"} over the theme's (app/colours.py)
    "colours": {},
    # the colour dialog's custom row, 16 "#rrggbb" (Qt 6 does not keep it); written by the dialog, not by Settings
    "colour_custom": [],
    # the 3D field's phase animation: cycles per 3 s (right-click on Play)
    "anim_speed": 1.0,
    # Stuffing and losses: the stuffing last set with OK (density, material, fibre, frame, flow resistivity, fill); a new
    # stuffing starts from it (the user, 7.12). Written by the dialog, not by Settings
    "stuffing_last": {},
    # the SPL plot's smoothing, 1/n octave, 0 none (right-click on the plot > Smoothing; display only)
    "spl_smoothing": 0,
    # the driver library's sort: column key (library_dialog.COLUMNS) and order; written by the library window
    "library_sort": {"key": "Maker", "order": "asc"},
    # Simulation settings > Tier 2 > Locate MKL: the folder of an Intel MKL installed by the user ("" : Intel's own
    # install folders are searched); every process finds it through SOLIDWAVES_MKL_DIR (engine/sparse_solve)
    "mkl_dir": "",
    # Controls: the 3D view's mouse (the user, 22.11 and 8.12: middle drag orbits, Shift + left drag pans, as in
    # SolidWorks; Ctrl + middle drag pans as well). zoom_step: % per wheel notch, 0 Auto (15 %)
    "orbit_button": "middle", "pan_button": "shift_left", "orbit_invert_y": False, "zoom_invert": False,
    "zoom_step": 0.0, "zoom_to_pointer": True,
    # the main window: maximised at start (the user, 22.11), else its last size and place; written when it closes
    "window_max": True, "window_rect": [],
}

# Settings key -> the view's control (viewer.CONTROLS)
CONTROL_KEYS = {"orbit_button": "orbit", "pan_button": "pan", "orbit_invert_y": "orbit_invert_y",
                "zoom_invert": "zoom_invert", "zoom_step": "zoom_step", "zoom_to_pointer": "zoom_to_pointer"}


# One-time changes of a stored value, each done once per settings file: (id, key, value, the Log line). The id is kept
# in the file's "migrated" list, so a later choice of the user sticks. B-328, the user 3.12: Replace geometry on by
# default. Builds before it stored False with every Settings OK, the old default, not a choice.
MIGRATIONS = (("replace_geometry_on", "replace_geometry", True,
               "Replace geometry is now on. Switch it off in File > Settings > Geometry."),)


def load(path: Path, notes: list | None = None) -> dict:
    """The settings: the file's over the defaults. A stored value a migration changes is changed once, the file
    written back with the migration's id, and its Log line added to `notes`."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:                                    # noqa: BLE001 - no file yet / unreadable: the defaults
        d = {}
    if "path_scale" in d and "path_thick" not in d:      # (the first version stored a scale, 1.0 = today's size)
        d["path_thick"] = int(round(float(d["path_scale"]) * 25))
    before = list(d.get("migrated") or [])
    done, changed = list(before), []
    for mid, key, value, line in MIGRATIONS:
        if mid in done or not d:                         # (no file yet: the defaults, nothing to migrate)
            continue
        done.append(mid)
        if key in d and d[key] != value:
            d[key] = value
            changed.append(line)
    if done != before:
        d["migrated"] = done
        try:
            save(path, {k: d[k] for k in ["migrated"] + [m[1] for m in MIGRATIONS if m[1] in d]})
        except OSError:                                  # a read-only folder: migrated again next time
            pass
        if notes is not None:
            notes.extend(changed)
    return {**DEFAULTS, **{k: v for k, v in d.items()}}


def save(path: Path, values: dict) -> None:
    p = Path(path)
    try:
        old = json.loads(p.read_text(encoding="utf-8"))
    except Exception:                                    # noqa: BLE001
        old = {}
    old.update(values)
    done = list(old.get("migrated") or [])               # a file this build writes needs none of the migrations
    old["migrated"] = done + [m[0] for m in MIGRATIONS if m[0] not in done]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(old, indent=1), encoding="utf-8")


def apply(window, s: dict, changed: set | None = None) -> None:
    """The settings into the running window (all of them, or only the keys in `changed`)."""
    from PySide6.QtWidgets import QApplication

    from ..engine.medium import local_air, set_air
    from . import theme
    ch = set(s) if changed is None else set(changed)
    same = changed is None and s["theme"] == theme.MODE and float(s["scale"]) == theme.SCALE
    if ch & {"theme", "scale"} and not same:             # (at start-up the default palette is already there)
        theme.SCALE = float(s["scale"])
        theme.set_mode(s["theme"], QApplication.instance())
    v = window.view
    if "memory_cap" in ch:                               # the memory cap for this and every worker process (the
        import os                                        # user, 7.12)
        from ..engine.compute import MEMORY_ENV
        if float(s.get("memory_cap") or 0) > 0:
            os.environ[MEMORY_ENV] = f"{float(s['memory_cap']):g}"
        else:
            os.environ.pop(MEMORY_ENV, None)
    if "mkl_dir" in ch:                                  # the fast solver's MKL for this and every worker process
        import os
        from ..engine.sparse_solve import MKL_DIR_ENV
        if s.get("mkl_dir"):
            os.environ[MKL_DIR_ENV] = str(s["mkl_dir"])
        else:
            os.environ.pop(MKL_DIR_ENV, None)
    if "colours" in ch:                                  # Settings > Colours: over the theme, then everything again
        from . import colours
        colours.apply(s.get("colours") or {})
        if changed is not None:
            v.refresh_colours()
            if getattr(window, "paths", None) is not None and getattr(v, "paths_on", False) and window.build is not None:
                v.set_paths(window.paths, window.path_colours(), window.build, show=True, **window._paths_view_opts())
            window.results.redraw()
            window.results._draw_tier0()                     # (the Tier 0 graph is not part of the redraw)
            src = getattr(window, "paths_run", None) or getattr(window, "paths", None)   # (a run's paths not yet
            if getattr(window, "paths_dialog", None) is not None and src is not None:      # shown first, B-016)
                from .dialogs import PathsDialog             # the Paths panel's swatches and legend
                try:                                         # the rows the user opened stay open
                    t = window.paths_dialog.tree
                    opened = {t.topLevelItem(k).text(0): t.topLevelItem(k).isExpanded()
                              for k in range(t.topLevelItemCount())}
                except RuntimeError:                         # (the panel already gone)
                    opened = {}
                window.paths_dialog = PathsDialog(window, src)
                window.work.set_paths_panel(window.paths_dialog)
                t = window.paths_dialog.tree
                for k in range(t.topLevelItemCount()):
                    if t.topLevelItem(k).text(0) in opened:
                        t.topLevelItem(k).setExpanded(opened[t.topLevelItem(k).text(0)])
            if hasattr(window, "_refresh"):
                window._refresh()                            # the tree's swatches
    if ch & set(CONTROL_KEYS) and hasattr(v, "set_controls"):
        v.set_controls(**{CONTROL_KEYS[k]: s.get(k, DEFAULTS[k]) for k in CONTROL_KEYS})
    if "edge_px" in ch:
        v.EDGE_PX = int(s["edge_px"])
    if "view_bg" in ch:
        v.set_background(s["view_bg"])
    if "path_thick" in ch:
        v.path_scale = float(s["path_thick"]) / 25.0      # 25 = the standard size
        if getattr(window, "paths", None) is not None and getattr(v, "paths_on", False) and window.build is not None:
            v.set_paths(window.paths, window.path_colours(), window.build, show=True, **window._paths_view_opts())
    if "origin" in ch and hasattr(v, "show_origin"):
        v.show_origin(bool(s["origin"]))
    if ch & {"air_local", "air_T", "air_alt", "air_rh"}:
        if hasattr(window, "apply_air"):                 # a project with its own air keeps it (Simulation settings)
            window.apply_air()
        else:
            set_air(local_air(s["air_T"], s["air_alt"], s["air_rh"]) if s["air_local"] else None)
    r = window.results
    if "markers" in ch:
        r.show_marks.setChecked(bool(s["markers"]))
    if "max_spl" in ch:
        r.show_max.setChecked(bool(s["max_spl"]))
    if "acc_band" in ch:
        r.show_band = bool(s["acc_band"])
        r.redraw()
    if ch & {"tabs_hidden", "tabs_order"}:
        r.arrange_tabs(s.get("tabs_order") or [], s.get("tabs_hidden") or [])
    if "spl_smoothing" in ch:
        r.set_smoothing(int(s.get("spl_smoothing") or 0), emit=False)
    if "field_budget_mb" in ch and getattr(window, "analyses", None) is not None:
        window.analyses.set_budget(float(s.get("field_budget_mb") or 0))
    if "anim_speed" in ch and getattr(window, "field", None) is not None:
        window.field.set_speed(float(s["anim_speed"] or 1.0), save=False)
    if ch & {"replace_geometry", "watch_step"} and hasattr(window, "geometry_options_changed"):
        window.geometry_options_changed()
