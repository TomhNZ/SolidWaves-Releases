"""Shared helpers of the dialogs: spin boxes, notes, directions, the tool keys, the floating windows' placement."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QEvent, QObject, QRect, QSize, Qt, QTimer
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import (QDoubleSpinBox, QFrame, QLabel, QPushButton, QScrollArea, QWidget)

from . import theme


def _valid(obj) -> bool:
    """The Qt object behind a Python wrapper still exists."""
    from shiboken6 import isValid
    return isValid(obj)


# ---- B-188: each file dialog opens in its own last folder -----------------------------------------------------------
# Qt's file dialogs share one last folder when they open with no start folder: after Locate MKL, File > Open project
# opened in Intel's folder. Each dialog has its key; its last folder is kept in the user settings ("dialog_dirs").
_DIRS: dict = {}


def dialog_dir(window, key: str, default: str = "") -> str:
    """The folder a file dialog opens in: where this dialog was last used, else `default`."""
    import os
    s = getattr(window, "user_settings", None) or {}
    for d in (_DIRS.get(key), (s.get("dialog_dirs") or {}).get(key)):
        if d and os.path.isdir(d):
            return d
    return default


def remember_dir(window, key: str, path, persist: bool = True) -> None:
    """The folder of a file or folder chosen in the dialog `key`, kept for its next opening; persist: in the user
    settings too, else for this session."""
    import os
    from pathlib import Path
    if not path:
        return
    p = Path(path[0] if isinstance(path, (list, tuple)) else path)
    d = str(p if p.is_dir() else p.parent)
    if not os.path.isdir(d):
        return
    _DIRS[key] = d
    s = getattr(window, "user_settings", None)
    if isinstance(s, dict) and persist:
        s["dialog_dirs"] = {**(s.get("dialog_dirs") or {}), key: d}
        if hasattr(window, "settings_file"):
            from . import settings as S
            try:
                S.save(window.settings_file(), {"dialog_dirs": s["dialog_dirs"]})
            except OSError:
                pass


AXES = "XYZ"


class SnapSpin(QDoubleSpinBox):
    """A spin box where a typed number outside the range snaps to the nearer limit on Enter or focus out. Empty or
    unparseable text goes back to the previous value (Qt's CorrectToNearestValue would commit 0 or the minimum)."""

    def _number(self, text):
        t = text.strip()
        if self.prefix() and t.startswith(self.prefix().strip()):
            t = t[len(self.prefix().strip()):]
        if self.suffix() and t.endswith(self.suffix().strip()):
            t = t[:-len(self.suffix().strip())]
        t = t.strip()
        if not t:
            return None
        v, ok = self.locale().toDouble(t)
        if not ok:
            try:
                v = float(t.replace(",", "."))
            except ValueError:
                return None
        return v if np.isfinite(v) else None

    def validate(self, text, pos):
        r = super().validate(text, pos)
        state = r[0] if isinstance(r, tuple) else r
        if state == QValidator.Invalid:
            v = self._number(text)
            if v is not None and (v > self.maximum() or v < self.minimum()):
                return QValidator.Intermediate, text, pos      # kept while typing; fixup clamps it
        return r

    def event(self, ev):
        """Tab / Shift+Tab: the typed text is taken before the focus moves on (B-078: with keyboard tracking off a
        value typed and left with Tab was lost where the box never had the focus, e.g. an inactive window)."""
        if ev.type() == QEvent.KeyPress and ev.key() in (Qt.Key_Tab, Qt.Key_Backtab):
            self.interpretText()
        return super().event(ev)

    def focusInEvent(self, ev):
        """B-361: the number selected when the box takes the focus, so typing replaces it (it added to the old value).
        A click that gives the focus selects it once the click is released; later clicks place the cursor."""
        super().focusInEvent(ev)
        self._select_on_release = ev.reason() == Qt.MouseFocusReason
        if not self._select_on_release:
            QTimer.singleShot(0, lambda: _valid(self) and self.hasFocus() and self.selectAll())

    def _released(self):
        """The click that gave the focus is released (on the box's text or its arrows): the number selected."""
        if getattr(self, "_select_on_release", False):
            self._select_on_release = False
            if not self.lineEdit().hasSelectedText():    # (a drag that selected part of it keeps that part)
                self.selectAll()

    def mouseReleaseEvent(self, ev):
        super().mouseReleaseEvent(ev)
        self._released()

    def eventFilter(self, obj, ev):
        if obj is self.lineEdit() and ev.type() == QEvent.MouseButtonRelease:
            QTimer.singleShot(0, lambda: _valid(self) and self._released())
        return super().eventFilter(obj, ev)

    def showEvent(self, ev):
        if not getattr(self, "_filtered", False):        # (the text's clicks go to the line edit, not the box)
            self._filtered = True
            self.lineEdit().installEventFilter(self)
        super().showEvent(ev)

    def fixup(self, text):
        v = self._number(text)
        if v is None:
            return text                                  # nothing to clamp: Qt restores the previous value
        v = min(max(v, self.minimum()), self.maximum())
        return self.prefix() + self.textFromValue(v) + self.suffix()


def _spin(value=0.0, lo=-1e6, hi=1e6, dec=1, suffix=" mm", step=1.0):
    s = SnapSpin()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSuffix(suffix)
    s.setSingleStep(step)
    s.setValue(value)
    s.setKeyboardTracking(False)
    return s


def _opening_of(openings, c) -> dict | None:
    """The fingerprint of the detected opening a built surface coincides with (centre within 2 mm, area within
    2 %), or None."""
    for op in openings:
        if abs(op.area - c["area"]) <= 0.02 * op.area and np.linalg.norm(np.asarray(op.centre) - np.asarray(c["centre"])) < 0.002:
            return op.fingerprint()
    return None


def _toggle(text):
    """A large two-state button (in an exclusive group) in place of a small radio button: the whole button reacts."""
    from PySide6.QtGui import QFontMetrics
    b = QPushButton(text)
    b.setCheckable(True)
    b.setMinimumHeight(28)
    b.setStyleSheet(f"QPushButton:checked{{border:2px solid {theme.ACC};font-weight:bold;}}")
    f = b.font()
    f.setBold(True)                                  # wide enough for the bold (checked) text: never clipped
    b.setMinimumWidth(QFontMetrics(f).horizontalAdvance(text) + 30)
    return b


def _note(text=""):
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet(f"color:{theme.TXT2};")
    return lab


def _dir(n):
    k = int(np.argmax(np.abs(n)))
    return ("+" if n[k] > 0 else "-") + AXES[k]


def _room(doc, o, v) -> float:
    """Distance (m) from o along v to the model's first face; inf when the ray leaves through an opening."""
    tri = getattr(doc, "_ray_tris", None)
    if tri is None:
        d = doc.display
        P, T = np.asarray(d["points"], float), np.asarray(d["triangles"])
        A = P[T[:, 0]]
        tri = (A, P[T[:, 1]] - A, P[T[:, 2]] - A)
        try:
            doc._ray_tris = tri
        except AttributeError:
            pass
    A, e1, e2 = tri
    v = np.asarray(v, float) / (np.linalg.norm(v) or 1.0)
    h = np.cross(v, e2)
    a = (e1 * h).sum(1)
    ok = np.abs(a) > 1e-14
    f = np.zeros_like(a)
    f[ok] = 1.0 / a[ok]
    sv = np.asarray(o, float) - A
    u = f * (sv * h).sum(1)
    q = np.cross(sv, e1)
    w = f * (q @ v)
    t = f * (e2 * q).sum(1)
    hit = ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 1e-3)
    return float(t[hit].min()) if hit.any() else float("inf")


def _piece_containing(pieces, point, normal) -> int | None:
    """Index of the section piece whose triangles contain `point` (m, projected on the plane)."""
    if point is None:
        return None
    q = np.asarray(point, float)
    n = np.asarray(normal, float)
    for i, pc in enumerate(pieces):
        P, T = pc["mesh"]["points"], pc["mesh"]["triangles"]
        a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        qp = q - ((q - a) @ n)[:, None] * n
        v0, v1, v2 = b - a, c - a, qp - a
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = d00 * d11 - d01 * d01
        with np.errstate(divide="ignore", invalid="ignore"):
            v = (d11 * d20 - d01 * d21) / den
            w = (d00 * d21 - d01 * d20) / den
        if np.any((v >= -1e-6) & (w >= -1e-6) & (v + w <= 1 + 1e-6)):
            return i
    return None


def commit_typed(widget):
    """Every spin box under `widget` takes the text typed into it and not yet entered (OK / Create pressed while a
    field still holds typed text: B-078)."""
    from PySide6.QtWidgets import QAbstractSpinBox
    for sp in widget.findChildren(QAbstractSpinBox):
        sp.interpretText()


class _ToolKeys:
    """Esc in a tool (in the dialog or the 3D view): the first press clears the selection, the next closes the tool
    (SolidWorks). A face selected before the tool opened is used by it (preselect)."""

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key_Escape:
            self.escape()
            return
        if ev.key() in (Qt.Key_Return, Qt.Key_Enter):   # the section tool open: Enter accepts the section first,
            view = getattr(getattr(self, "w", None), "view", None)      # the next Enter the tool (VM5)
            if view is not None and view.secbar.isVisible():
                view.section_ok()
                return
        super().keyPressEvent(ev)

    def escape(self):
        """An element opened for editing closes at once (its surface stays); a new one clears the pick first."""
        if getattr(self, "old", None) is not None or not self.clear_selection():
            self.reject()

    def clear_selection(self) -> bool:
        return self.picker.clear_selection()

    def preselect(self, tag) -> bool:
        return self.picker.preselect(tag)


class ToolEnter(QObject):
    """Enter / Return confirms the tool docked in the window (R17): its Create / Save / OK when enabled, wherever the
    focus is in the window (the tool, the 3D view, the signal canvas). The section bar open: Enter accepts the section
    first; a value just typed in a field: Enter takes the value first (the next Enter confirms). Not while a popup (an open combo list, a menu) or a modal window has the keys, not in a text editor, and a
    focused Cancel cancels. With a tool docked the signal canvas no longer opens a block's tool on Enter."""
    w, _typed, _inner = None, None, False        # (B-215: a key after its state went is passed on)

    def __init__(self, window):
        super().__init__(window)
        self.w = window
        self._typed = None                               # the field typed in since the last Enter
        self._inner = False                              # an Enter this filter passes to that field itself

    def eventFilter(self, obj, ev):
        if ev.type() != QEvent.KeyPress or self._inner or self.w is None:
            return False
        if ev.key() not in (Qt.Key_Return, Qt.Key_Enter):
            if (ev.text().isprintable() and ev.text()) or ev.key() in (Qt.Key_Backspace, Qt.Key_Delete):
                from PySide6.QtWidgets import QAbstractSpinBox, QLineEdit
                if isinstance(obj, (QAbstractSpinBox, QLineEdit)):
                    self._typed = obj
            return False
        if not obj.isWidgetType() or ev.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier
                                                       | Qt.ShiftModifier):
            return False                                 # (the QWindow first: the widget's turn comes next, L1)
        typed, self._typed = self._typed, None
        try:
            return self._enter(obj, ev, typed)
        except RuntimeError:                             # the tool deleted meanwhile
            return False

    def _enter(self, obj, ev, typed) -> bool:
        from PySide6.QtWidgets import QApplication, QComboBox, QDialogButtonBox, QPlainTextEdit, QTextEdit
        w = self.w
        h = getattr(w, "tool_host", None)
        if obj.window() is not w:
            return False
        if QApplication.activePopupWidget() is not None or QApplication.activeModalWidget() is not None:
            return False
        if isinstance(obj, (QPlainTextEdit, QTextEdit)) or (isinstance(obj, QComboBox) and obj.view().isVisible()):
            return False
        view = getattr(w, "view", None)
        if h is None or h.scroll.widget() is None:       # B-224: no tool open, the section bar open: Enter accepts
            from PySide6.QtWidgets import QAbstractSpinBox   # the section, wherever the focus is in the window (the
            own = obj is getattr(view, "vtk", None) or (     # bar's fields and the view: the view's own filter)
                isinstance(obj, QAbstractSpinBox) and view is not None and view.secbar.isAncestorOf(obj))
            if view is not None and view.secbar.isVisible() and not own:
                view.section_ok()
                return True
            return False
        if view is not None and view.secbar.isVisible():
            view.section_ok()                            # the section tool first, the next Enter the tool (VM5)
            return True
        bb = h.buttons
        ok = bb.button(QDialogButtonBox.Ok) if bb is not None else None
        cancel = bb.button(QDialogButtonBox.Cancel) if bb is not None else None
        if cancel is not None and obj is cancel:
            cancel.click()
            return True
        fw = QApplication.focusWidget()
        if typed is not None and any(x is not None and (x is typed or x.isAncestorOf(typed) or typed.isAncestorOf(x))
                                     for x in (obj, fw)):
            from PySide6.QtGui import QKeyEvent          # a value typed, not yet taken: this Enter is the field's
            self._inner = True                           # (it takes the value, as before), the next one confirms the
            try:                                         # tool; not passed on to the tool as well
                QApplication.sendEvent(obj, QKeyEvent(QEvent.KeyPress, ev.key(), ev.modifiers(), ev.text()))
            finally:
                self._inner = False
            return True
        if ok is not None and ok.isEnabled() and ok.isVisible():
            ok.click()
            return True
        ed = getattr(w, "signal_editor", None)           # nothing to confirm: no other tool from the canvas either
        return bool(ed is not None and (obj is ed or ed.isAncestorOf(obj)))


def _describe_surface(c: dict) -> str:
    """Area and direction (the pieces of a plane are counted by the picker's prompt and list)."""
    return f"Area: <b>{c['area'] * 1e4:.1f} cm²</b>, facing {_dir(c['normal'])}"


def _still_open(c: dict) -> str:
    return (f"Still open: it lies in <b>{c['plus']}</b>, which has another opening. "
            "Add the driver, port or boundary that closes it.")



# ---- floating windows: centred on the main window first, then where the user left them (VM 08.11 P1) -------------
_SESSION: dict[str, QRect] = {}                      # windows without a parent: key -> last geometry


def _outermost(wd: QWidget) -> QWidget:
    """The top-level window the dialog belongs to (a library's editor: the main window, not the library)."""
    top = wd
    while top.parentWidget() is not None:
        top = top.parentWidget()
    return top.window()


def _places(dlg: QWidget) -> dict:
    """The geometries kept for this program run: on the main window (one per session), else module-wide."""
    top = _outermost(dlg)
    if top is dlg:
        return _SESSION
    d = getattr(top, "_swv_places", None)
    if d is None:
        d = {}
        try:
            top._swv_places = d
        except AttributeError:
            return _SESSION
    return d


def _available(dlg: QWidget, rect: QRect | None = None) -> QRect:
    """The usable area (without the taskbar) of the screen holding `rect`'s centre, else the main window's screen."""
    from PySide6.QtGui import QGuiApplication
    scr = QGuiApplication.screenAt(rect.center()) if rect is not None else None
    if scr is None:
        scr = _outermost(dlg).screen() or QGuiApplication.primaryScreen()
    return scr.availableGeometry()


def _fit_rect(dlg: QWidget, rect: QRect, avail: QRect) -> QRect:
    """`rect` (the client area) moved and, if larger, shrunk so the whole frame lies inside `avail`."""
    fg, g = dlg.frameGeometry(), dlg.geometry()
    ml, mt = g.x() - fg.x(), g.y() - fg.y()           # the frame (title bar) once the window manager added it
    mr, mb = fg.right() - g.right(), fg.bottom() - g.bottom()
    area = avail.adjusted(ml, mt, -mr, -mb)
    w = max(min(rect.width(), area.width()), 1)
    h = max(min(rect.height(), area.height()), 1)
    x = min(max(rect.x(), area.x()), area.x() + area.width() - w)
    y = min(max(rect.y(), area.y()), area.y() + area.height() - h)
    return QRect(x, y, w, h)


class _Placer(QObject):
    """Event filter of one floating window (place). B-215: it holds its window only as its Qt parent, never as a
    Python attribute. The window held it and it held the window: Python's garbage collector cleared that cycle while
    both Qt objects lived on, and the next event of the window raised "'_Placer' object has no attribute 'dlg'" (VM
    27.11, after TH2's Tier 1 run). An event that finds the filter's state gone is passed on."""
    key, fit, _busy = None, False, False

    def __init__(self, dlg: QWidget, key: str, fit: bool):
        super().__init__(dlg)
        self.key, self.fit = key, fit
        self._busy = False
        dlg.installEventFilter(self)

    @property
    def dlg(self):
        return self.parent()

    def _alive(self) -> bool:
        """The filter's own state and its window are still there."""
        return "key" in self.__dict__ and _valid(self) and self.parent() is not None

    def _wanted(self, size: QSize) -> QSize:
        d = self.dlg
        for sc in d.findChildren(FitScroll):             # a form filled since: its size asked again now
            sc.updateGeometry()
        if d.layout() is not None:
            d.layout().activate()
        want = size.expandedTo(d.minimumSizeHint())
        return want.expandedTo(d.sizeHint()) if self.fit else want

    def place(self):
        d = self.dlg
        if d.layout() is not None:
            d.layout().activate()
        saved = _places(d).get(self.key)
        if saved is not None:                            # where the user left it in this session
            rect = QRect(saved.topLeft(), self._wanted(saved.size()))
        else:                                            # first time: centred on the main window
            size = self._wanted(d.size())
            top = _outermost(d)
            c = top.frameGeometry().center() if top is not d else _available(d).center()
            rect = QRect(c.x() - size.width() // 2, c.y() - size.height() // 2, size.width(), size.height())
        self._set(_fit_rect(d, rect, _available(d, rect)))

    def clamp(self):
        """Kept inside the screen's usable area: the bottom never below the taskbar."""
        if not self._alive():                            # (a timer after the window went)
            return
        d = self.dlg
        if not d.isVisible():
            return
        g = d.geometry()
        r = _fit_rect(d, g, _available(d, g))
        if r != g:
            self._set(r)

    def grow(self):
        """As large as its content wants (fit windows), within the screen."""
        d = self.dlg
        if d.layout() is not None:
            d.layout().activate()
        g = d.geometry()
        self._set(_fit_rect(d, QRect(g.topLeft(), self._wanted(g.size())), _available(d, g)))

    def _set(self, r: QRect):
        self._busy = True
        try:
            self.dlg.setGeometry(r)
        finally:
            self._busy = False

    def keep(self):
        if self.dlg.isVisible() or not self.dlg.geometry().isEmpty():
            _places(self.dlg)[self.key] = QRect(self.dlg.geometry())

    def eventFilter(self, obj, ev):
        if not self._alive():                            # B-215
            return False
        t = ev.type()
        if obj is self.dlg:
            if t == QEvent.Show and not ev.spontaneous():
                self.place()
                QTimer.singleShot(0, self.clamp)         # again once the window manager's frame is known
            elif t == QEvent.Hide:
                self.keep()
            elif t == QEvent.Resize and not self._busy and self.dlg.isVisible():
                old, new = ev.oldSize(), ev.size()
                if old.isValid() and (new.height() > old.height() or new.width() > old.width()):
                    QTimer.singleShot(0, self.clamp)     # grown while open: the bottom back on the screen
        return False


def place(dlg: QWidget, key: str, fit: bool = False) -> QWidget:
    """A floating window's placement: the first show in the session centred on the main window, at least its minimum
    size, inside the screen's usable area; later shows where the user left it (the screen's area again); grown while
    open, moved up so the bottom stays on the screen. `fit`: at least as large as its content (sizeHint) on every
    show. Returns dlg."""
    if getattr(dlg, "_swv_placer", None) is None:
        dlg._swv_placer = _Placer(dlg, key, fit)
    return dlg


def grow_to_content(dlg: QWidget):
    """A placed window as large as its content now wants, within the screen (a form that got more fields)."""
    p = getattr(dlg, "_swv_placer", None)
    if p is not None and dlg.isVisible():
        p.grow()


def place_main(win: QWidget, rect: QRect | None = None):
    """The main window's first show: no larger than the screen's usable area, centred on it (1600 x 1000 does not
    fit a 1920 x 1080 screen at 125 %); its frame, known after the show, kept inside too. `rect`: the size and place
    the user left it in, kept inside the usable area of its screen."""
    if rect is not None and rect.width() > 100 and rect.height() > 100:
        win.setGeometry(_fit_rect(win, rect, _available(win, rect)))
    else:
        avail = _available(win)
        r = QRect(0, 0, min(win.width(), avail.width()), min(win.height(), avail.height()))
        r.moveCenter(avail.center())
        win.setGeometry(_fit_rect(win, r, avail))

    def again():
        a = _available(win)
        g = win.geometry()
        f = _fit_rect(win, g, a)
        if f != g and not win.isMaximized():
            win.setGeometry(f)
    QTimer.singleShot(0, again)


class FitScroll(QScrollArea):
    """A form that scrolls vertically when the screen is too small (125-150 % scaling), with its content's size as
    its size hint, so the window opens as large as the form."""

    def __init__(self, widget: QWidget):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setWidget(widget)
        widget.installEventFilter(self)

    def eventFilter(self, obj, ev):
        if obj is self.widget() and ev.type() == QEvent.LayoutRequest:
            self.updateGeometry()                        # the form changed: the window's layout asks again
        return super().eventFilter(obj, ev)

    def _extra(self) -> int:
        return 2 * self.frameWidth() + self.verticalScrollBar().sizeHint().width()

    def sizeHint(self):
        w = self.widget()
        return super().sizeHint() if w is None else w.sizeHint() + QSize(self._extra(), 2 * self.frameWidth())

    def minimumSizeHint(self):
        w = self.widget()
        if w is None:
            return super().minimumSizeHint()
        return QSize(w.minimumSizeHint().width() + self._extra(), min(w.sizeHint().height(), 160))
