"""Settings > Colours (2026-11-05, as SolidWorks' Colors page): the colours of the 3D view, the path lines and the
plots, each a named item with the theme's colour as its default; the user's changes are stored as overrides
{key: "#rrggbb"} in the settings and laid over the theme (again after a theme switch)."""
from __future__ import annotations

from . import errors
from . import results, theme   # (results first: its palette listener runs before the overrides')

# (key, group, label); the default comes from the theme (and the plots' palette) of the current mode
ITEMS = [
    ("view_bg_top", "3D view", "Background, top"),
    ("view_bg_bottom", "3D view", "Background, bottom"),
    ("solid", "3D view", "Model"),
    ("edges", "3D view", "Edges"),
    ("section_cap", "3D view", "Section cap"),
    ("highlight", "3D view", "Selected item"),
    ("prehighlight", "3D view", "Item under the cursor"),
] + [(f"path_{k + 1}", "Path lines", f"Acoustic line {k + 1}") for k in range(10)] + [
    ("plot_sum", "Plots", "Summed / total curve"),
] + [(f"plot_{k + 1}", "Plots", f"Curve {k + 1}") for k in range(6)]

_VIEW = {"solid": "SOLID", "edges": "EDGES", "section_cap": "SECTION_CAP", "highlight": "HIGHLIGHT",
         "prehighlight": "PREHIGHLIGHT"}
_PRISTINE = {k: getattr(theme, v) for k, v in _VIEW.items()}   # theme-independent view colours as shipped
OVERRIDES: dict = {}


def to_hex(c) -> str:
    if isinstance(c, str):
        return c.lower()
    return "#%02x%02x%02x" % tuple(int(round(255 * float(x))) for x in c[:3])


def to_rgb(h: str) -> tuple:
    return tuple(int(h[j:j + 2], 16) / 255 for j in (1, 3, 5))


def defaults() -> dict:
    """key -> "#rrggbb" as the current theme ships it."""
    pal = theme.LIGHT if theme.MODE == "light" else theme.DARK
    plots = results.default_palette(theme.MODE)
    out = {"view_bg_top": to_hex(pal["VIEW_BG_TOP"]), "view_bg_bottom": to_hex(pal["VIEW_BG_BOTTOM"])}
    out.update({k: to_hex(v) for k, v in _PRISTINE.items()})
    out.update({f"path_{k + 1}": c.lower() for k, c in enumerate(pal["PATHS"])})
    out["plot_sum"] = plots["SUM"].lower()
    out.update({f"plot_{k + 1}": c.lower() for k, c in enumerate(plots["COLOURS"])})
    return out


def current() -> dict:
    return {**defaults(), **OVERRIDES}


def apply(overrides: dict | None) -> None:
    """Lay the overrides over the theme and the plots' palette (the defaults where none)."""
    OVERRIDES.clear()
    OVERRIDES.update({k: v for k, v in (overrides or {}).items() if k in dict((i[0], 1) for i in ITEMS)})
    c = current()
    theme.VIEW_BG_TOP, theme.VIEW_BG_BOTTOM = to_rgb(c["view_bg_top"]), to_rgb(c["view_bg_bottom"])
    for k, name in _VIEW.items():
        setattr(theme, name, to_rgb(c[k]))
    theme.PATHS = tuple(c[f"path_{k + 1}"] for k in range(10))
    results.SUM = c["plot_sum"]
    results.COLOURS = [c[f"plot_{k + 1}"] for k in range(6)]


def _after_theme():                                      # a theme switch: its palette, then the overrides again
    apply(dict(OVERRIDES))


theme.on_change(_after_theme)

# The colour dialog's basic colours: the Windows ChooseColor 48 as SolidWorks shows them, row by row (8 x 6), one
# hue family per column; Windows repeats #400040 at row 6 column 7, here #404040 completes the grey ramp.
BASIC = ["#ff8080", "#ffff80", "#80ff80", "#00ff80", "#80ffff", "#0080ff", "#ff80c0", "#ff80ff",
         "#ff0000", "#ffff00", "#80ff00", "#00ff40", "#00ffff", "#0080c0", "#8080c0", "#ff00ff",
         "#804040", "#ff8040", "#00ff00", "#008080", "#004080", "#8080ff", "#800040", "#ff0080",
         "#800000", "#ff8000", "#008000", "#008040", "#0000ff", "#0000a0", "#800080", "#8000ff",
         "#400000", "#804000", "#004000", "#004040", "#000080", "#000040", "#400040", "#400080",
         "#000000", "#808000", "#808040", "#808080", "#408080", "#c0c0c0", "#404040", "#ffffff"]
BASIC_COLS, BASIC_ROWS = 8, 6
CUSTOM_N = 16                                            # the dialog's custom row: 2 x 8, the user's own


def basic_index(row: int, col: int) -> int:
    """Qt's index of a basic colour well: the wells are filled column by column."""
    return col * BASIC_ROWS + row


def _settings_owner(widget):
    """The main window above `widget` (its settings file), or None; tests that keep the user's file get None."""
    w = widget
    while w is not None and not hasattr(w, "settings_file"):
        w = w.parentWidget()
    if w is None or (getattr(w, "_no_prompt", False) and "settings_file" not in vars(w)):
        return None
    return w


def _stored_custom(owner) -> list:
    from . import settings as S
    vals = S.load(owner.settings_file()).get("colour_custom")
    vals = vals if isinstance(vals, list) else []
    return [h.lower() for h in vals if isinstance(h, str) and len(h) == 7 and h.startswith("#")][:CUSTOM_N]


def _save_custom(owner) -> None:
    """The custom row into the settings (Qt 6 forgets it at exit); written only when it changed (white: unset)."""
    from PySide6.QtWidgets import QColorDialog

    from . import settings as S
    vals = [QColorDialog.customColor(i).name() for i in range(CUSTOM_N)]
    old = _stored_custom(owner)
    if vals == old + ["#ffffff"] * (CUSTOM_N - len(old)):
        return
    try:
        S.save(owner.settings_file(), {"colour_custom": vals})
    except OSError as ex:
        if hasattr(owner, "work"):
            owner.work.message(f"Settings not saved. {errors.reason(ex)}")
        return
    owner.user_settings = {**(getattr(owner, "user_settings", None) or {}), "colour_custom": vals}


def colour_dialog(parent, colour, title: str):
    """Qt's colour dialog with the SolidWorks / Windows basic colours and the user's saved custom colours (HSV, RGB,
    HTML and the screen picker as Qt has them). Not shown: the caller connects colorSelected and opens it."""
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QColorDialog
    for r in range(BASIC_ROWS):
        for c in range(BASIC_COLS):
            QColorDialog.setStandardColor(basic_index(r, c), QColor(BASIC[r * BASIC_COLS + c]))
    owner = _settings_owner(parent)
    if owner is not None:
        for i, h in enumerate(_stored_custom(owner)):
            QColorDialog.setCustomColor(i, QColor(h))
    dlg = QColorDialog(QColor(colour), parent)
    dlg.setOption(QColorDialog.DontUseNativeDialog)      # (a native dialog, macOS or a GTK theme, has its own grid)
    dlg.setWindowTitle(title)
    from .dialog_base import place
    place(dlg, "colour")
    if owner is not None:
        dlg.finished.connect(lambda _r, owner=owner: _save_custom(owner))
    return dlg
