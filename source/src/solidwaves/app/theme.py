"""Dark and light themes (classic four-pane layout, modernised in the style of SolidWorks 2026); dark the default."""
from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QGuiApplication, QPalette
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QComboBox, QStyledItemDelegate

# The two palettes (Settings > Appearance > Theme; dark is the default). Module names below (BG, TXT, ACC, ...) hold
# the current palette's values: set_mode() rewrites them, and code reads them when it draws.
DARK = dict(
    BG="#2b2d31", PANEL="#26282c", PANEL2="#1f2023", HEAD="#33363b", EDGE="#18191c",
    TXT="#dfe1e5", TXT2="#9aa0a8", ACC="#3d8ee6", ACC2="#2f6db3", BRIGHT="#ffffff", TITLE="#eceef1",
    OK="#5cb85c", WARN="#f0ad4e", ERR="#e06c6c", PENDING="#8a9099", NOTE="#5aa9e6",
    MENUBAR="#232428", HOVER="#3a3d43", MENU="#2f3136", DISABLED="#6b7078", SEP="#45484f", ALT="#2a2c30",
    GRIDLINE="#36393f", HEADTXT="#c9ccd1", BUTTON="#3a3d43", BUTTONHOVER="#44474e", FIELDEDGE="#50545c",
    FIELDHOVER="#6d727b", DROP="#34373d", DROPHOVER="#40444b", ITEMHOVER="#565a63", TIPEDGE="#5a5e66",
    STATUS="#1d1e21", STATUSTXT="#b8bcc3", CHECKED="#2f4f73", TOOLHEAD="#26282c", HUD="#202124", VIEWTAG="#cfd3d9",
    ARROW="#c9ccd1",
    PLOT_BG="#26282c", PLOT_FG="#c9ccd1", PLOT_GRID="#3a3d43", PLOT_KEY="#2f3136", SUM="#ffffff",
    CANVAS="#232428", CANVAS_GRID="#2c2e33", NODE="#2b2d31", NODE_EDGE="#4a4e56", NODE_TXT="#eceef1",
    NODE_SUB="#aeb3bb", PORT="#3a3d43", PORT_EDGE="#cfd3d9", WIRE="#8a8f99",
    VIEW_BG_TOP=(0.337, 0.357, 0.400), VIEW_BG_BOTTOM=(0.090, 0.094, 0.106),
    PATHS=("#56B4E9", "#E69F00", "#009E73", "#CC79A7", "#F0E442", "#0072B2", "#D55E00", "#9AD0C2", "#B39DDB", "#A1887F"),
)
LIGHT = dict(
    BG="#eceef1", PANEL="#f7f8fa", PANEL2="#ffffff", HEAD="#e1e4e8", EDGE="#c4c8ce",
    TXT="#1f2328", TXT2="#5c636d", ACC="#1f6fd1", ACC2="#2f7ae0", BRIGHT="#000000", TITLE="#16191d",
    OK="#2e8b3a", WARN="#b26a00", ERR="#c0392b", PENDING="#6b7280", NOTE="#1f6fd1",
    MENUBAR="#e4e7eb", HOVER="#d9dde3", MENU="#ffffff", DISABLED="#9aa0a8", SEP="#d0d4da", ALT="#f0f2f5",
    GRIDLINE="#dde0e5", HEADTXT="#30353c", BUTTON="#ffffff", BUTTONHOVER="#eef1f5", FIELDEDGE="#b9bec6",
    FIELDHOVER="#8f96a0", DROP="#f0f2f5", DROPHOVER="#e2e6eb", ITEMHOVER="#d6e4f7", TIPEDGE="#b9bec6",
    STATUS="#e4e7eb", STATUSTXT="#3c424a", CHECKED="#d3e3f8", TOOLHEAD="#ffffff", HUD="#ffffff", VIEWTAG="#30353c",
    ARROW="#4a5058",
    PLOT_BG="#ffffff", PLOT_FG="#30353c", PLOT_GRID="#dfe2e6", PLOT_KEY="#ffffff", SUM="#111111",
    CANVAS="#f4f5f7", CANVAS_GRID="#e4e6ea", NODE="#ffffff", NODE_EDGE="#b9bec6", NODE_TXT="#16191d",
    NODE_SUB="#5c636d", PORT="#ffffff", PORT_EDGE="#5c636d", WIRE="#7a818b",
    VIEW_BG_TOP=(0.960, 0.965, 0.975), VIEW_BG_BOTTOM=(0.780, 0.800, 0.835),
    PATHS=("#1f78b4", "#d17a00", "#1b8a5a", "#b8478a", "#8f7c00", "#0b4f8a", "#c0392b", "#4c9a8a", "#7b5cc4", "#7d5a3c"),
)
MODE = "dark"
SCALE = 1.0
globals().update(DARK)
BG, PANEL, ALT, BUTTON, TXT, TXT2, ACC2, HEAD, ARROW = (DARK[k] for k in (   # named for readers and linters;
    "BG", "PANEL", "ALT", "BUTTON", "TXT", "TXT2", "ACC2", "HEAD", "ARROW"))     # set_mode rewrites them all

# 3D view colours (the model itself is the same in both palettes)
SOLID = (0.77, 0.79, 0.82)
EDGES = (0.10, 0.10, 0.10)
SECTION_CAP = (0.79, 0.56, 0.33)
HIGHLIGHT = (0.24, 0.56, 0.90)
PREHIGHLIGHT = (0.1, 0.95, 1.0)                  # an edge or face under the cursor (cyan)

QSS_TEMPLATE = """
* {{ color: {TXT}; }}
QMainWindow, QDialog {{ background: {BG}; }}
QMenuBar {{ background: {MENUBAR}; padding: 1px 4px; }}
QMenuBar::item {{ padding: 4px 10px; background: transparent; }}
QMenuBar::item:selected {{ background: {HOVER}; border-radius: 3px; }}
QMenu {{ background: {MENU}; border: 1px solid {EDGE}; padding: 4px; }}
QMenu::item {{ padding: 5px 24px 5px 22px; }}
QMenu::item:selected {{ background: {ACC2}; color: white; border-radius: 3px; }}
QMenu::item:disabled {{ color: {DISABLED}; }}
QMenu::separator {{ height: 1px; background: {SEP}; margin: 4px 8px; }}
QTabWidget::pane {{ border: 1px solid {EDGE}; background: {MENU}; top: -1px; border-radius: 4px; }}
QTabBar::tab {{ background: {PANEL}; color: {TXT2}; padding: 6px 14px; border: 1px solid {EDGE}; border-bottom: none;
               border-top-left-radius: 4px; border-top-right-radius: 4px; margin-right: 1px; }}
QTabBar::tab:selected {{ background: {MENU}; color: {BRIGHT}; border-top: 2px solid {ACC}; }}
QTreeWidget, QTableWidget, QPlainTextEdit {{ background: {PANEL}; alternate-background-color: {ALT}; border: 1px solid {EDGE};
               border-radius: 4px; selection-background-color: {ACC2}; gridline-color: {GRIDLINE}; }}
QTreeWidget::item {{ padding: 2px 0; }}
QTreeWidget::item:selected, QTableWidget::item:selected {{ background: {ACC2}; color: white; }}
QHeaderView::section {{ background: {HEAD}; color: {HEADTXT}; border: none; border-right: 1px solid {EDGE};
                        border-bottom: 1px solid {EDGE}; padding: 5px 6px; font-weight: 600; }}
QPushButton {{ background: {BUTTON}; border: 1px solid {EDGE}; border-radius: 4px; padding: 6px 14px; }}
QPushButton:hover {{ background: {BUTTONHOVER}; }}
QPushButton:disabled {{ color: {DISABLED}; }}
QPushButton:checked {{ background: {CHECKED}; border: 1px solid {ACC}; }}
QLineEdit, QComboBox, QAbstractSpinBox {{ background: {PANEL2}; border: 1px solid {FIELDEDGE}; border-radius: 4px; padding: 3px 6px; }}
QLineEdit:hover, QComboBox:hover, QAbstractSpinBox:hover {{ border-color: {FIELDHOVER}; }}
QLineEdit:focus, QComboBox:focus, QAbstractSpinBox:focus {{ border-color: {ACC}; }}
QLineEdit:disabled, QComboBox:disabled, QAbstractSpinBox:disabled {{ color: {DISABLED}; }}
/* drop-down lists show their button, so they do not read as plain text fields */
QComboBox {{ padding-right: 26px; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right; width: 22px;
                        background: {DROP}; border-left: 1px solid {FIELDEDGE};
                        border-top-right-radius: 4px; border-bottom-right-radius: 4px; }}
QComboBox::drop-down:hover {{ background: {DROPHOVER}; }}
QComboBox::down-arrow {{ image: url(@DOWN@); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{ background: {MENU}; border: 1px solid {EDGE}; selection-background-color: {ITEMHOVER}; outline: 0; }}
/* the item under the mouse light, the others dark (the popup's "selected" item is the hovered one) */
QComboBox QAbstractItemView::item {{ padding: 4px 8px; min-height: 18px; color: {TXT}; background: {MENU}; }}
QComboBox QAbstractItemView::item:hover, QComboBox QAbstractItemView::item:selected {{ background: {ITEMHOVER}; color: {BRIGHT}; }}
QComboBox QAbstractItemView::item:disabled {{ color: {DISABLED}; }}
/* number fields are plain fields with units (audit D2): no step arrows, the wheel only when focused */
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ width: 0px; border: none; background: transparent; }}
QAbstractSpinBox::up-arrow, QAbstractSpinBox::down-arrow {{ image: none; width: 0px; height: 0px; }}
/* a count with step arrows (Settings > Results > Compare keeps) */
QSpinBox#stepped {{ padding-right: 18px; }}
QSpinBox#stepped::up-button {{ subcontrol-origin: border; subcontrol-position: top right; width: 16px; border-left: 1px solid {FIELDEDGE}; }}
QSpinBox#stepped::down-button {{ subcontrol-origin: border; subcontrol-position: bottom right; width: 16px; border-left: 1px solid {FIELDEDGE}; }}
QSpinBox#stepped::up-button:hover, QSpinBox#stepped::down-button:hover {{ background: {HOVER}; }}
QSpinBox#stepped::up-arrow {{ image: url(@UP@); width: 9px; height: 9px; }}
QSpinBox#stepped::down-arrow {{ image: url(@DOWN@); width: 9px; height: 9px; }}
QListWidget {{ background: {PANEL2}; border: 1px solid {FIELDEDGE}; border-radius: 4px; }}
QListWidget::item:selected {{ background: {ACC2}; color: white; }}
QListWidget::item:disabled {{ color: {DISABLED}; }}
QGroupBox {{ border: 1px solid {SEP}; border-radius: 4px; margin-top: 10px; padding-top: 6px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; color: {TXT2}; }}
QToolTip {{ background: {MENU}; color: {TITLE}; border: 1px solid {TIPEDGE}; padding: 4px 6px; }}
QStatusBar {{ background: {STATUS}; color: {STATUSTXT}; border-top: 1px solid {EDGE}; }}
QStatusBar QLabel {{ padding: 2px 10px; border-left: 1px solid {HOVER}; color: {STATUSTXT}; }}
QSplitter::handle {{ background: {BG}; }}
QToolBar {{ background: {BG}; border: none; spacing: 2px; padding: 2px 6px; }}
QToolBar::separator {{ background: {SEP}; width: 1px; margin: 6px 6px; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 5px; padding: 3px 6px; color: {TXT}; }}
QToolButton:hover {{ background: {HOVER}; }}
QToolButton:checked {{ background: {CHECKED}; border-color: {ACC}; }}
/* overlays on the 3D view sit on a native OpenGL window: they must be opaque and square, or the
   uncovered pixels show stale content (seen on Windows) */
QToolButton:disabled {{ color: {DISABLED}; }}
QSlider::groove:horizontal {{ height: 4px; background: {SEP}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {ACC}; width: 14px; margin: -6px 0; border-radius: 7px; }}
QSlider::sub-page:horizontal {{ background: {ACC}; border-radius: 2px; }}
QFrame#pane {{ background: {MENU}; border: 1px solid {EDGE}; border-radius: 6px; }}
QWidget#paneHead {{ background: {HEAD}; border-top-left-radius: 6px; border-top-right-radius: 6px; }}
QLabel#paneTitle {{ background: transparent; font-weight: 600; color: {TITLE}; }}
QWidget#toolHead {{ background: {TOOLHEAD}; border: 1px solid {EDGE}; border-radius: 4px; }}
QLabel#toolTitle {{ background: transparent; font-weight: 600; color: {TITLE}; }}
QFrame#hud {{ background: {HUD}; border: 1px solid {SEP}; border-radius: 0px; }}
QFrame#hudrow {{ background: transparent; border: none; }}
QLabel#viewTag {{ color: {VIEWTAG}; background: {HUD}; border-radius: 0px; padding: 3px 8px; }}
"""
QSS = QSS_TEMPLATE.format(**DARK)
_LISTENERS = []                                  # callbacks after a palette change (plots, 3D view, signal editor)


def on_change(fn) -> None:
    """Call fn after a palette change; a bound method is held weakly (a closed window drops out)."""
    import weakref
    _LISTENERS.append(weakref.WeakMethod(fn) if hasattr(fn, "__self__") else (lambda: fn))


def system_mode() -> str:
    """"dark" or "light" from the operating system's colour scheme (Qt 6.5+); dark when unknown."""
    try:
        from PySide6.QtGui import QGuiApplication
        cs = QGuiApplication.styleHints().colorScheme()
        return "light" if cs == Qt.ColorScheme.Light else "dark"
    except Exception:                            # noqa: BLE001 - an older Qt: the default
        return "dark"


def set_mode(mode: str, app=None) -> str:
    """Switch the palette: "dark", "light" or "system" (follows the OS). Rewrites this module's colour names, the
    style sheet and the application palette, then calls the listeners. Returns the palette used."""
    global MODE, QSS
    want = system_mode() if mode == "system" else ("light" if mode == "light" else "dark")
    before = LIGHT if MODE == "light" else DARK
    MODE = want
    pal = LIGHT if want == "light" else DARK
    globals().update(pal)
    QSS = QSS_TEMPLATE.format(**pal)
    app = app or QApplication.instance()
    if app is not None:
        apply(app)
        _retint_icons(app)
        if before is not pal:
            _restyle_inline(app, before, pal)
    for ref in list(_LISTENERS):
        fn = ref()
        if fn is None:
            _LISTENERS.remove(ref)
            continue
        try:
            fn()
        except RuntimeError:                     # its widgets are gone (a closed window)
            _LISTENERS.remove(ref)
        except Exception:                        # noqa: BLE001 - one listener must not stop the others
            pass
    return want


def _restyle_inline(app, old: dict, new: dict) -> None:
    """Widgets with their own style sheet (a grey note, a coloured line): the old palette's colours swapped for the
    new one's."""
    import re
    swap = {}
    for k, v in old.items():
        if isinstance(v, str) and v.startswith("#") and new.get(k, v) != v:
            swap.setdefault(v.lower(), new[k])
    if not swap:
        return
    rx = re.compile(r"#[0-9a-fA-F]{6}\b")
    for w in app.allWidgets():
        ss = w.styleSheet()
        if ss and "#" in ss:
            ns = rx.sub(lambda m: swap.get(m.group(0).lower(), m.group(0)), ss)
            if ns != ss:
                w.setStyleSheet(ns)


def set_icon(obj, name: str, color: str | None = None) -> None:
    """An icon that follows the palette: set now and set again when the theme changes."""
    obj.setProperty("swv_icon", name)
    obj.setProperty("swv_icon_color", color or "")
    obj.setIcon(icon(name, color))


def _retint_icons(app) -> None:
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QAbstractButton
    objs = list(app.allWidgets())
    for w in app.topLevelWidgets():
        objs += w.findChildren(QAction)
    for o in objs:
        if isinstance(o, (QAbstractButton, QAction)) and o.property("swv_icon"):
            o.setIcon(icon(o.property("swv_icon"), o.property("swv_icon_color") or None))


def apply(app) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    for role, col in [(QPalette.Window, BG), (QPalette.Base, PANEL), (QPalette.AlternateBase, ALT),
                      (QPalette.Button, BUTTON), (QPalette.Text, TXT), (QPalette.WindowText, TXT),
                      (QPalette.ButtonText, TXT), (QPalette.Highlight, ACC2), (QPalette.HighlightedText, "#ffffff"),
                      (QPalette.ToolTipBase, HEAD), (QPalette.ToolTipText, TXT), (QPalette.PlaceholderText, TXT2)]:
        pal.setColor(role, QColor(col))
    app.setPalette(pal)
    from PySide6.QtWidgets import QToolTip
    QToolTip.setPalette(pal)                     # Windows draws tooltips with the system palette otherwise
    f = QFont("Inter")
    f.setPointSizeF(9 * SCALE)                   # Settings > Appearance > Interface scale
    app.setFont(f)
    arrows = _arrow_images()
    app.setStyleSheet(QSS.replace("@DOWN@", arrows["down"]).replace("@UP@", arrows["up"]))
    if not hasattr(app, "_combo_items"):             # drop-down items styled by the sheet (hover), not the menu look
        app._combo_items = _ComboItems(app)
        app.installEventFilter(app._combo_items)
    if not hasattr(app, "_tip_wrap"):                # long tooltips wrap (VM round 8, V7)
        app._tip_wrap = _TipWrap(app)
        app.installEventFilter(app._tip_wrap)
        for effect in (Qt.UI_AnimateTooltip, Qt.UI_FadeTooltip):   # Windows' slide-in grabs and sizes the tip
            QApplication.setEffectEnabled(effect, False)          # before it is shown, so before the wrap


# ---- tooltips ------------------------------------------------------------------------------------------------------
TIP_CHARS = 70                                   # a long plain tooltip wraps at this many average characters
_TIP_FLAGS = int(Qt.AlignLeft | Qt.TextExpandTabs)   # as QLabel lays out a plain tooltip


class _TipWrap(QObject):
    """Every tooltip is drawn by Qt's one tooltip label (QTipLabel): those of widgets, tree / table items, headers,
    tabs, menu actions and combo popup items. A plain-text tip wider than TIP_CHARS average characters (the Interface
    scale with them) is word-wrapped to that width, never narrower than its longest word (a file path stays whole)
    and never wider than the screen, then placed at the cursor again (Qt placed it for its one-line width). Rich-text
    tips, which Qt wraps itself, are left alone. A group box's tip set with title_tip() shows over its title row only,
    not over the controls inside."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._busy = False
        self._anchor = None                      # the help event's global position: where the tip being made points

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t == QEvent.ToolTip:
            return self._help(obj, ev)
        if t in (QEvent.Resize, QEvent.Show) and not self._busy and obj.isWidgetType() \
                and obj.metaObject().className() == "QTipLabel":
            self._busy = True                    # (the label's own resize below sends Resize again)
            try:
                if t == QEvent.Resize:
                    self._fit(obj)
                elif obj.property("swv_wrapped"):
                    self._place(obj)
            finally:
                self._busy = False
        return False

    def _help(self, obj, ev) -> bool:
        if self._anchor is None:
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0, self._drop_anchor)  # the tip is made while this event is handled
        self._anchor = ev.globalPos()
        if obj.property("swv_title_tip") and obj.isWidgetType() and ev.pos().y() >= obj.contentsRect().top():
            from PySide6.QtWidgets import QToolTip
            QToolTip.hideText()                  # below a group box's title row: no tip (title_tip)
            return True
        return False

    def _drop_anchor(self):
        self._anchor = None

    @staticmethod
    def _fit(lab) -> None:
        """Wrap the label when its plain text is longer than TIP_CHARS: the width from the text, so the same text
        always gets the same size (Qt sizes the label again when it reuses it for another tip)."""
        from PySide6 import QtGui
        from PySide6.QtCore import QRect, QSize
        text = lab.text()
        if not text or QtGui.Qt.mightBeRichText(text):
            lab.setProperty("swv_wrapped", False)
            return
        if lab.wordWrap():                       # Qt wraps a tip wider than the screen, at its own width
            lab.setWordWrap(False)
        fm = lab.fontMetrics()
        one = lab.sizeHint()                     # one line per paragraph, with the label's margins
        cap = fm.averageCharWidth() * TIP_CHARS
        if one.width() <= cap:
            lab.setProperty("swv_wrapped", False)
            return
        extra = one.width() - fm.boundingRect(QRect(0, 0, 4000, 4000), _TIP_FLAGS, text).width()
        token = max((fm.horizontalAdvance(w) for w in text.split()), default=0)
        scr = lab.screen() or QGuiApplication.primaryScreen()
        width = min(max(cap, token + extra + 2), scr.availableGeometry().width())
        used = fm.boundingRect(QRect(0, 0, width - extra, 4000), _TIP_FLAGS | int(Qt.TextWordWrap), text).width()
        width = min(width, used + extra + 2)     # no empty band on the right
        lab.setWordWrap(True)
        size = QSize(width, lab.heightForWidth(width))
        if lab.size() != size:
            lab.resize(size)
        lab.setProperty("swv_wrapped", True)

    def _place(self, lab) -> None:
        """As Qt places a tip (below right of the cursor, flipped at the screen's edges), for the wrapped size. A tip
        shown by QToolTip.showText outside a help event (no anchor) points where its caller said, not necessarily at
        the cursor: it keeps Qt's place, kept on the screen."""
        from PySide6.QtCore import QPoint
        pos = self._anchor
        if pos is None:
            g = (lab.screen() or QGuiApplication.primaryScreen()).availableGeometry()
            lab.move(max(g.x(), min(lab.x(), g.x() + g.width() - lab.width())),
                     max(g.y(), min(lab.y(), g.y() + g.height() - lab.height())))
            return
        scr = QGuiApplication.screenAt(pos) or lab.screen() or QGuiApplication.primaryScreen()
        g = scr.availableGeometry()
        dy = lab.y() - pos.y()                   # Qt's offset: one cursor height below, unless it flipped
        p = pos + QPoint(2, dy if 0 < dy <= 64 else 16)
        w, h = lab.width(), lab.height()
        if p.x() + w > g.x() + g.width():
            p.setX(p.x() - 4 - w)
        if p.y() + h > g.y() + g.height():
            p.setY(p.y() - 24 - h)
        p.setX(max(g.x(), min(p.x(), g.x() + g.width() - w)))
        p.setY(max(g.y(), min(p.y(), g.y() + g.height() - h)))
        lab.move(p)


def title_tip(box, text: str) -> None:
    """A group box's tooltip that shows over its title row (and its check box) only: the controls inside have their
    own tips, or none."""
    box.setToolTip(text)
    box.setProperty("swv_title_tip", True)


def shortcut_text(action) -> str:
    """The action's (first) shortcut as the menus show it, e.g. 'Ctrl+P'; '' without one."""
    from PySide6.QtGui import QKeySequence
    return action.shortcut().toString(QKeySequence.NativeText)


def command_tip(action, desc: str | None = None, name: str | None = None) -> str:
    """'Name (shortcut): description' for a button that runs an action (ribbon, the view's bar): the name and the
    shortcut read from the action, so the tip follows a changed key; the description given, else the action's own
    tooltip (none when that is only Qt's default, the action's text)."""
    text = action.text().replace("&&", "\0").replace("&", "").replace("\0", "&")
    plain = text.replace("...", "").replace("\u2026", "").strip()
    name = name or plain
    if desc is None:
        desc = action.toolTip()
        if desc.replace("...", "").replace("\u2026", "").strip() in (plain, name):
            desc = ""
    key = shortcut_text(action)
    head = f"{name} ({key})" if key else name
    return f"{head}: {desc}" if desc else head


class _CommandTip(QObject):
    """Keeps a button's tooltip at command_tip(action): a QToolButton puts its default action's own tooltip back on
    every change of the action (enabled, checked, text), and the action's changed() comes after that. A child of the
    button: its connections go with the button."""

    def __init__(self, button, action, desc=None, name=None):
        super().__init__(button)
        self.action, self.desc, self.name = action, desc, name
        action.changed.connect(self.apply)
        self.apply()

    def set_desc(self, desc):
        """A new line after the name (Undo / Redo: the step)."""
        self.desc = desc
        self.apply()

    def apply(self, *_):
        from shiboken6 import isValid
        b = self.parent()
        if b is None or not isValid(self.action):       # (a window being closed)
            return
        tip = command_tip(self.action, self.desc, self.name)
        if b.toolTip() != tip:
            b.setToolTip(tip)


def bind_command_tip(button, action, desc: str | None = None, name: str | None = None) -> _CommandTip:
    """The button's tooltip 'Name (shortcut): description' from the action, kept in step with it. Returns the
    binder: its set_desc() changes the description."""
    old = getattr(button, "_swv_command_tip", None)
    if old is not None:                          # bound again: the old binder, without a button, does nothing and
        old.setParent(None)                      # goes with its connection
        old.deleteLater()
    button._swv_command_tip = _CommandTip(button, action, desc, name)
    return button._swv_command_tip


class _ComboItems(QObject):
    """Every drop-down list gets a styled item delegate when it is polished: Fusion's menu-like delegate ignores the
    style sheet's item rules, and drew the item under the mouse darker than the others. An application-wide filter
    sees every QObject, the top-level QWindow too (a real key press goes there first): widget calls only after
    isWidgetType() (VM 11.11, L1)."""

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t == QEvent.Polish and isinstance(obj, QComboBox) and not obj.property("swv_items"):
            obj.setProperty("swv_items", True)
            obj.setItemDelegate(QStyledItemDelegate(obj))
        elif t == QEvent.Polish and isinstance(obj, QAbstractSpinBox) and not obj.property("swv_plain"):
            obj.setProperty("swv_plain", True)           # a plain number field with its unit (audit D2): the style
            obj.setFocusPolicy(Qt.StrongFocus)           # sheet gives its step buttons no width (setButtonSymbols left
                                                         # the edit field 1 px wide under the sheet)
        elif t == QEvent.Wheel and isinstance(obj, (QAbstractSpinBox, QComboBox)) and not obj.hasFocus():
            par = obj.parentWidget()                      # an unfocused field passes the wheel on: a scrolling panel
            if par is not None:                           # scrolls instead of changing the value under the mouse
                QApplication.sendEvent(par, ev)
            return True
        elif t == QEvent.KeyPress and obj.isWidgetType() and ev.key() in (Qt.Key_Backspace, Qt.Key_Delete):
            sb = obj if isinstance(obj, QAbstractSpinBox) else (obj.parentWidget() if obj.parentWidget() is not None
                                                                and isinstance(obj.parentWidget(), QAbstractSpinBox)
                                                                else None)
            suffix = sb.suffix() if sb is not None and hasattr(sb, "suffix") else ""
            if suffix:                                    # behind the unit: the digits before it go (VM 03.11.26)
                le = sb.lineEdit()
                n = len(le.text()) - len(suffix)
                if not le.hasSelectedText() and le.cursorPosition() >= n and (
                        ev.key() == Qt.Key_Backspace or le.cursorPosition() >= len(le.text())):
                    le.setCursorPosition(n)
                    le.backspace()
                    return True
        return False


def _arrow_images() -> dict:
    """Small arrow images for the style sheet (it takes image files, not icons)."""
    import tempfile
    from pathlib import Path
    folder = Path(tempfile.gettempdir()) / f"solidwaves-theme-{MODE}"
    folder.mkdir(exist_ok=True)
    out = {}
    for key, name in (("down", "chevron-down"), ("up", "chevron-up")):
        path = folder / f"{key}.png"
        icon(name, ARROW).pixmap(32, 32).save(str(path))
        out[key] = path.as_posix()
    return out


def icon(name: str, color: str | None = None):
    """Material Design icon via QtAwesome (bundled offline), in the palette's text colour unless given."""
    import qtawesome as qta
    return qta.icon("mdi6." + name, color=color or TXT)


def elided_label(text: str = ""):
    """A one-line label that ends in "…" when it is cut (never clipped mid-letter)."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPainter
    from PySide6.QtWidgets import QLabel, QSizePolicy

    class _Elided(QLabel):
        def paintEvent(self, ev):
            p = QPainter(self)
            p.setPen(self.palette().color(self.foregroundRole()))
            r = self.contentsRect()
            p.drawText(r, int(Qt.AlignVCenter | Qt.AlignLeft),
                       self.fontMetrics().elidedText(self.text(), Qt.ElideRight, r.width()))
            p.end()

    lab = _Elided(text)
    lab.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    return lab
