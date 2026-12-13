"""A colour edited in place (VM round 8, V19; as SolidWorks): right-click an air space's swatch in the element tree or
the Paths panel, or a plot's key entry, and 'Colour: Acoustic line 2' offers the quick grid (the colour dialog's 48),
the theme's colours, Default and More colours.... The entry names the Settings > Colours slot it changes: a swatch
shows a slot (every space on acoustic line 2 takes it, the second and later ones a shade of it), a key entry is
Curve N. The 3D view (a plot: that plot) previews the colour under the mouse; a choice is stored and applied as the
Colours page does it (one settings write, the same refresh); Esc cancels the preview."""
from __future__ import annotations

from PySide6.QtCore import QObject, QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QMenu, QToolTip, QWidget, QWidgetAction

from . import errors
from . import colours, theme

CELL, GAP, PAD = 18, 3, 8                                # the grid's cells and spacing (logical px)


def label(key: str) -> str:
    """The slot's name on the Colours page: 'Acoustic line 2', 'Curve 2', 'Summed / total curve'."""
    return next((lab for k, _g, lab in colours.ITEMS if k == key), key)


def swatch_icon(hexc: str, size: int = 14) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(QColor(hexc))
    return QIcon(pm)


def theme_row(key: str) -> list:
    """The theme's own colours of the slot's group: [(hex, tooltip)] (the path lines', or the curves')."""
    d = colours.defaults()
    keys = ([f"path_{k + 1}" for k in range(10)] if key.startswith("path_") else
            [f"plot_{k + 1}" for k in range(6)] + ["plot_sum"])
    return [(d[k], f"Theme, {label(k)}: {d[k]}") for k in keys if k in d]


class QuickGrid(QWidget):
    """The 48 basic colours (8 x 6, as the colour dialog shows them) and, under 'Theme', the theme's colours of the
    slot's group. The slot's colour is ringed; hover previews, a click (or Enter) chooses; arrow keys move."""
    hovered = Signal(str)                                # "" when the mouse leaves the cells
    picked = Signal(str)

    def __init__(self, current: str, row: list, parent=None):
        super().__init__(parent)
        self.current = (current or "").lower()
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.cells = []                                  # (QRect, hex, tooltip)
        cols, rows = colours.BASIC_COLS, colours.BASIC_ROWS
        width = cols * CELL + (cols - 1) * GAP
        for r in range(rows):
            for c in range(cols):
                h = colours.BASIC[r * cols + c].lower()
                self.cells.append((QRect(PAD + c * (CELL + GAP), PAD + r * (CELL + GAP), CELL, CELL), h, h))
        self.n_basic = len(self.cells)
        fm = self.fontMetrics()
        self.theme_y = PAD + rows * (CELL + GAP) + 4      # the 'Theme' label's top
        y = self.theme_y + fm.height() + 3
        n = max(len(row), 1)
        cw = (width - (n - 1) * GAP) / n                 # the row spans the grid's width (10 path colours)
        for k, (h, tip) in enumerate(row):
            x0, x1 = PAD + round(k * (cw + GAP)), PAD + round(k * (cw + GAP) + cw)
            self.cells.append((QRect(x0, y, x1 - x0, CELL), h.lower(), tip))
        self._size = QSize(width + 2 * PAD, y + CELL + PAD)
        self.hover = -1

    def sizeHint(self):
        return self._size

    def minimumSizeHint(self):
        return self._size

    def cell_at(self, pos) -> int:
        return next((i for i, (r, _h, _t) in enumerate(self.cells) if r.adjusted(-1, -1, 1, 1).contains(pos)), -1)

    def cell_centre(self, hexc: str) -> QPoint:
        """(For tests) the centre of the first cell of that colour."""
        return next(r.center() for r, h, _t in self.cells if h == hexc.lower())

    def _set_hover(self, i: int):
        if i != self.hover:
            self.hover = i
            self.update()
            self.hovered.emit(self.cells[i][1] if i >= 0 else "")

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)
        p.setPen(QColor(theme.TXT2))
        p.drawText(QRect(PAD, self.theme_y, self.width() - 2 * PAD, self.fontMetrics().height()),
                   Qt.AlignLeft | Qt.AlignVCenter, "Theme")
        edge = QColor(0, 0, 0, 110) if theme.MODE == "dark" else QColor(0, 0, 0, 70)
        for i, (r, h, _t) in enumerate(self.cells):
            p.fillRect(r, QColor(h))
            p.setPen(edge)
            p.drawRect(r.adjusted(0, 0, -1, -1))
        cur = next((i for i, (_r, h, _t) in enumerate(self.cells) if h == self.current), -1)
        for i, colour in ((cur, theme.ACC), (self.hover, theme.BRIGHT)):
            if i >= 0:
                p.setPen(QPen(QColor(colour), 2))
                p.drawRect(self.cells[i][0].adjusted(-2, -2, 1, 1))
        p.end()

    def mouseMoveEvent(self, ev):
        self._set_hover(self.cell_at(ev.position().toPoint()))

    def leaveEvent(self, _ev):
        self._set_hover(-1)

    def mouseReleaseEvent(self, ev):
        i = self.cell_at(ev.position().toPoint())
        if i >= 0 and ev.button() == Qt.LeftButton:
            self.picked.emit(self.cells[i][1])

    def mousePressEvent(self, ev):                       # (the menu must not close on the press)
        ev.accept()

    def event(self, ev):
        from PySide6.QtCore import QEvent
        if ev.type() == QEvent.ToolTip:
            i = self.cell_at(ev.pos())
            if i >= 0:
                QToolTip.showText(ev.globalPos(), self.cells[i][2], self, self.cells[i][0])
            else:
                QToolTip.hideText()
            return True
        return super().event(ev)

    def keyPressEvent(self, ev):
        k = ev.key()
        if k in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space) and self.hover >= 0:
            self.picked.emit(self.cells[self.hover][1])
            return
        if k not in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down):
            ev.ignore()                                  # Esc and the rest: the menu's
            return
        cols = colours.BASIC_COLS
        i = self.hover if self.hover >= 0 else next((j for j, c in enumerate(self.cells) if c[1] == self.current), 0)
        if i < self.n_basic:
            r, c = divmod(i, cols)
            if k == Qt.Key_Left:
                if c == 0:
                    ev.ignore()                          # off the left: back to the menu above, as a menu's Left
                    return
                c -= 1
            elif k == Qt.Key_Right:
                c = min(c + 1, cols - 1)
            elif k == Qt.Key_Up:
                if r == 0:
                    ev.ignore()                          # off the top: the menu's entries above
                    return
                r -= 1
            else:
                r += 1
            j = r * cols + c
            if j >= self.n_basic:                        # down into the theme row
                n = len(self.cells) - self.n_basic
                j = self.n_basic + min(int(c * n / cols), n - 1) if n else i
        else:
            n = len(self.cells) - self.n_basic
            t = i - self.n_basic
            if k == Qt.Key_Down or (k == Qt.Key_Left and t == 0):
                ev.ignore()                              # off the bottom: Default, More colours...; the left: back
                return
            if k == Qt.Key_Up:
                j = (colours.BASIC_ROWS - 1) * cols + min(int(t * cols / max(n, 1)), cols - 1)
            else:
                j = self.n_basic + max(0, min(n - 1, t + (1 if k == Qt.Key_Right else -1)))
        self._set_hover(j)


class ColourEdit(QObject):
    """One in-place edit of a slot: the preview while choosing (the 3D view, or the plot it was opened from), the
    choice stored as the Colours page stores it, the preview undone when nothing is chosen (Esc)."""

    def __init__(self, window, key: str, plot=None):
        super().__init__(window)
        self.w, self.key, self.plot = window, key, plot
        self.base = dict(colours.OVERRIDES)              # the overrides before the preview
        self.shown = None                                # the colour previewed, or None
        self.done = False
        self.dialog = None
        self.menu = self.grid = None                     # the submenu and its grid (add_entry)
        self._saved = []                                 # (artist, colour) recoloured in the plot
        self._pending = None
        self._timer = QTimer(self)                       # hovering across the grid: one redraw per pause
        self._timer.setSingleShot(True)
        self._timer.setInterval(30)
        self._timer.timeout.connect(lambda: self.preview(self._pending))

    def current(self) -> str:
        return colours.current()[self.key]

    # ---- the preview ---------------------------------------------------------------------------
    def hover(self, hexc):
        if self.done:
            return
        self._pending = (hexc or None)
        self._timer.start()

    def _view_on(self) -> bool:
        w, v = self.w, self.w.view
        field = getattr(w, "field", None)
        return bool(getattr(w, "paths", None) is not None and getattr(v, "paths_on", False) and w.build is not None
                    and getattr(field, "mode", None) is None)   # (the field colours by value, not by slot)

    def _view_paths(self):
        w = self.w
        w.view.set_paths(w.paths, w.path_colours(), w.build, show=True, **w._paths_view_opts())

    def preview(self, hexc):
        """The colour (None: the slot's own again) in the 3D view, or in the plot it was opened from."""
        self._timer.stop()
        hexc = hexc.lower() if hexc else None
        if hexc == self.shown:
            return
        if self.plot is not None:
            self._plot_colour(hexc)
        elif self.key.startswith("path_") and self._view_on():
            colours.apply({**self.base, self.key: hexc} if hexc else self.base)
            self._view_paths()
        self.shown = hexc

    def _plot_colour(self, hexc):
        t = self.plot
        for a, c in self._saved:                         # back to the drawn colours first
            a.set_color(c)
        self._saved = []
        if hexc:
            arts = [ln for ax in t.fig.axes for ln in ax.get_lines() if ln.get_gid() == self.key]
            for leg in list(t.fig.legends) + [ax.get_legend() for ax in t.fig.axes if ax.get_legend() is not None]:
                src = getattr(leg, "_swv_src", None) or []
                arts += [hd for s, hd in zip(src, leg.legend_handles) if hd is not None and s.get_gid() == self.key]
            for a in arts:
                self._saved.append((a, a.get_color()))
                a.set_color(hexc)
        t.canvas.draw_idle()

    def cancel(self):
        """Esc (or the menu left without a choice, the dialog cancelled): the preview undone."""
        if self.done:
            return
        self._timer.stop()
        self.preview(None)

    # ---- the choice ----------------------------------------------------------------------------
    def choose(self, hexc):
        """A colour (None: Default) chosen: the menus close, then it is stored and applied everywhere."""
        if self.done:
            return
        self.done = True
        self._timer.stop()
        for _ in range(8):                               # the menu and its submenu
            p = QApplication.activePopupWidget()
            if p is None:
                break
            p.close()
        QTimer.singleShot(0, lambda: self._store(hexc))

    def _store(self, hexc):
        self._saved, self.shown = [], None               # (settings.apply draws the view and the plots again)
        store(self.w, self.key, hexc, self.base)

    def more(self):
        """More colours...: the colour dialog; its current colour previewed, OK applies, Cancel / Esc undoes."""
        dlg = colours.colour_dialog(self.w, self.current(), f"Colour: {label(self.key)}")
        dlg.currentColorChanged.connect(lambda c: self.hover(c.name()))
        dlg.colorSelected.connect(lambda c: self.choose(c.name()))
        dlg.rejected.connect(self.cancel)
        dlg.finished.connect(lambda _r: dlg.deleteLater())
        self.dialog = dlg
        self.w.colour_edit = self                        # (for tests)
        dlg.open()
        return dlg


def store(window, key: str, hexc, base: dict | None = None) -> None:
    """The slot's colour (None or the theme's: Default) into the settings as the Colours page writes it, then the
    same refresh (settings.apply: the view, the plots, the Paths panel, the tree)."""
    from . import settings as S
    ov = dict(colours.OVERRIDES if base is None else base)
    if hexc is None or hexc.lower() == colours.defaults()[key]:
        ov.pop(key, None)
    else:
        ov[key] = hexc.lower()
    w = window
    if not (getattr(w, "_no_prompt", False) and "settings_file" not in vars(w)):   # (tests keep the user's file)
        try:
            S.save(w.settings_file(), {"colours": ov})
        except OSError as ex:
            w.work.message(f"Settings not saved. {errors.reason(ex)}")
    w.user_settings = {**(getattr(w, "user_settings", None) or {}), "colours": ov}
    S.apply(w, {**S.DEFAULTS, **w.user_settings}, {"colours"})


def add_entry(menu: QMenu, window, key: str, plot=None, shade_of: str | None = None) -> QMenu:
    """'Colour: <slot>' in `menu`: a submenu with the quick grid and the theme's colours, Default and More
    colours.... Its icon is the slot's own colour (a second space on a line shows a shade of it: lighter in the dark
    theme, darker in the light)."""
    cur = colours.current()[key]
    sub = menu.addMenu(swatch_icon(cur), f"Colour: {label(key)}")
    menu.setToolTipsVisible(True)
    sub.setToolTipsVisible(True)
    shade = "lighter" if theme.MODE == "dark" else "darker"   # (window_paths._shade)
    tip = (f"{shade_of} shows a {shade} shade of {label(key).lower()}" if shade_of else
           f"All air spaces on {label(key).lower()}" if key.startswith("path_") else f"{label(key)} in every plot")
    sub.menuAction().setToolTip(tip)
    from shiboken6 import isValid
    old = getattr(window, "colour_edit", None)          # the last right-click's, unless its dialog is still open
    if isinstance(old, ColourEdit) and isValid(old) and not (old.dialog is not None and isValid(old.dialog)
                                                             and old.dialog.isVisible()):
        old.deleteLater()
    edit = ColourEdit(window, key, plot)
    window.colour_edit = edit                            # (for tests)
    grid = QuickGrid(cur, theme_row(key))
    grid.hovered.connect(edit.hover)
    grid.picked.connect(edit.choose)
    wa = QWidgetAction(sub)
    wa.setDefaultWidget(grid)
    sub.addAction(wa)
    sub.aboutToShow.connect(lambda: QTimer.singleShot(0, grid.setFocus))   # the arrow keys move in the grid
    sub.grid = grid
    sub.addSeparator()
    d = colours.defaults()[key]
    a = sub.addAction(swatch_icon(d), "Default", lambda: edit.choose(None))
    a.setToolTip(f"The theme's colour: {d}")
    a.setEnabled(key in colours.OVERRIDES)
    sub.default_action = a
    m = sub.addAction("More colours...", edit.more)
    m.setToolTip("Basic and custom colours, HSV, RGB, HTML and the screen picker")
    sub.more_action = m
    sub.hovered.connect(lambda act: edit.hover(d if act is a else None) if act is not wa else None)
    sub.aboutToHide.connect(edit.cancel)
    menu.aboutToHide.connect(edit.cancel)
    edit.menu, edit.grid = sub, grid                     # (keeps the submenu's attributes for tests)
    return sub


def add_space_entry(menu: QMenu, window, name: str) -> QMenu | None:
    """The entry for an air space's swatch: its acoustic line's slot."""
    slot = window.path_slots().get(name)
    if slot is None:
        return None
    key, k = slot
    return add_entry(menu, window, key, shade_of=name if k else None)
