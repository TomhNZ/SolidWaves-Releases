"""The signal chain editor (Crossover > Signal chain): shown in the 3D Model pane in place of the view.

Blocks from the palette on the left are placed by a drag onto the canvas, or by a click on the palette and a click
on the canvas (as a CAD tool: pick the feature, then where). Dropped on a wire, a block is inserted into it; on empty
space it stands alone. A drag from a block's output (right) to another block's input (left) wires them. Delete
removes the selection; a removed block's wire closes (its input joins its outputs). Double-click a block (or Enter)
to edit it in the docked tool pane. Every change is one undo step (SetSignal)."""
from __future__ import annotations

import copy

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainterPath, QPainterPathStroker, QPen, QTransform
from PySide6.QtWidgets import (QGraphicsItem, QGraphicsPathItem, QGraphicsRectItem, QGraphicsScene, QGraphicsTextItem,
                               QGraphicsView, QHBoxLayout, QLabel, QMenu, QToolButton, QTreeWidget, QTreeWidgetItem,
                               QVBoxLayout, QWidget)

from ..engine import dsp
from . import theme

NODE_W, NODE_H, PORT_R = 150.0, 62.0, 5.5
GAP_X, GAP_Y = 50.0, 40.0                                # the arranged spacing between blocks (columns, rows)
CLEAR = 16.0                                             # blocks closer than this count as overlapping
CATEGORY = {"hp": "#5aa9e6", "lp": "#5aa9e6", "bp": "#5aa9e6", "allpass": "#5aa9e6", "xo": "#c792ea",
            "peq": "#5cb85c", "notch": "#5cb85c", "shelf": "#5cb85c", "gain": "#f0ad4e", "delay": "#f0ad4e",
            "polarity": "#f0ad4e", "mix": "#9aa0a6", "input": "#cfd3d9", "output": "#e06c6c"}
PALETTE = [("Filters", [("hp", "High-pass"), ("lp", "Low-pass"), ("bp", "Band-pass"), ("allpass", "All-pass")]),
           ("Crossovers", [("xo2", "Crossover 2-way"), ("xo3", "Crossover 3-way")]),
           ("EQ", [("peq", "Parametric EQ"), ("notch", "Notch"), ("shelf", "Shelf")]),
           ("Level and time", [("gain", "Gain"), ("delay", "Delay"), ("polarity", "Polarity")]),
           ("Routing", [("mix", "Mixer"), ("input", "Input"), ("output", "Output")])]
MIME = "application/x-solidwaves-block"


def new_block(kind: str, bid: str) -> dict:
    """A block with sensible starting values."""
    d = {"hp": dict(type="hp", family="BW", order=2, f=25.0),
         "lp": dict(type="lp", family="LR", order=4, f=2000.0),
         "bp": dict(type="bp", family="LR", order=4, f_low=100.0, f_high=2000.0),
         "allpass": dict(type="allpass", order=2, f=1000.0, Q=0.707),
         "xo2": dict(type="xo", family="LR", order=4, f=[300.0], auto_polarity=False),   # polarity: the outputs'
         "xo3": dict(type="xo", family="LR", order=4, f=[300.0, 3000.0], auto_polarity=False),
         "peq": dict(type="peq", bands=[dict(type="peak", f=1000.0, Q=1.0, gain=0.0, on=True)]),
         "notch": dict(type="notch", bands=[dict(type="notch", f=1000.0, Q=5.0, on=True)]),
         "shelf": dict(type="shelf", bands=[dict(type="lowshelf", f=100.0, Q=0.707, gain=3.0, on=True)]),
         "gain": dict(type="gain", db=0.0), "delay": dict(type="delay", ms=0.0),
         "polarity": dict(type="polarity", invert=False), "mix": dict(type="mix")}[kind]
    return dict(d, id=bid)


def block_name(b: dict) -> str:
    return b.get("name") or dsp.BLOCK_TYPES.get(b["type"], b["type"])


def _ports_out(b: dict) -> list:
    return dsp.xo_ports(b) if b.get("type") == "xo" else [""]


# ---- the graph's items ------------------------------------------------------------------------------
class NodeItem(QGraphicsRectItem):
    """A block, an input or an output."""

    def __init__(self, editor, nid: str, kind: str, data: dict):
        super().__init__(0, 0, NODE_W, NODE_H)
        self.ed, self.nid, self.kind, self.data = editor, nid, kind, data
        self.setFlags(QGraphicsItem.ItemIsSelectable | QGraphicsItem.ItemIsMovable | QGraphicsItem.ItemSendsGeometryChanges)
        self.setBrush(QBrush(QColor(theme.NODE)))
        self.setPen(QPen(QColor(theme.NODE_EDGE), 1.2))
        self.setAcceptHoverEvents(True)
        cat = "input" if kind == "input" else "output" if kind == "output" else data.get("type", "mix")
        strip = QGraphicsRectItem(0, 0, 5, NODE_H, self)
        strip.setBrush(QBrush(QColor(CATEGORY.get(cat, "#9aa0a6"))))
        strip.setPen(QPen(Qt.NoPen))
        title = QGraphicsTextItem(self)
        f = QFont()
        f.setBold(True)
        f.setPointSizeF(8.5)
        title.setFont(f)
        title.setDefaultTextColor(QColor(theme.NODE_TXT))
        title.setPos(10, 3)
        self.title = title
        sub = QGraphicsTextItem(self)
        f2 = QFont()
        f2.setPointSizeF(7.5)
        sub.setFont(f2)
        sub.setDefaultTextColor(QColor(theme.NODE_SUB))
        sub.setPos(10, 22)
        sub.setTextWidth(NODE_W - 16)
        self.sub = sub
        self.in_port = None if kind == "input" else QPointF(0, NODE_H / 2)
        outs = [] if kind == "output" else (_ports_out(data) if kind == "block" else [""])
        self.out_ports = {}
        for i, pt in enumerate(outs):
            y = NODE_H * (i + 1) / (len(outs) + 1)
            self.out_ports[pt] = QPointF(NODE_W, y)
        self.refresh()

    def refresh(self):
        d = self.data
        self.low = False
        grp = self.is_group()
        if grp != getattr(self, "_grp", None):           # the stack of cards comes or goes: a new bounding rect
            self.prepareGeometryChange()
            self._grp = grp
        if self.kind == "input":
            self.title.setPlainText(d.get("name", "Input"))
            self.sub.setPlainText("Drive = 0 dB")
        elif self.kind == "output" and len(d.get("drivers", [])) > 1:   # a group: one amplifier channel
            from ..engine import wiring
            ds = d.get("drivers", [])
            self.title.setPlainText(f"{d.get('name', 'Output')} · {len(ds)} drivers")
            R = wiring.nominal(d, self.ed.re_of())
            LOW_LOAD = wiring.LOW_LOAD
            self.low = bool(R and R < LOW_LOAD)          # the group's Re below 2 ohm: shown red on the block
            load = [f"Re {R:.1f} Ω"] if R else []
            line = " · ".join([wiring.describe(d)] + load + (["inverted"] if d.get("invert") else []))
            from PySide6.QtGui import QFontMetricsF
            names = QFontMetricsF(self.sub.font()).elidedText(", ".join(ds), Qt.ElideRight, NODE_W - 22)
            if self.low:
                import html
                red = f"<span style='color:{theme.ERR};'>{html.escape(load[0])}</span>"
                self.sub.setHtml(html.escape(line).replace(html.escape(load[0]), red, 1) + "<br>" + html.escape(names))
            else:
                self.sub.setPlainText(f"{line}\n{names}")
            rev = [x for x in d.get("reverse", []) if x in ds]
            self.setToolTip("\n".join(["Drivers: " + ", ".join(ds)]
                                      + ([f"Reversed: {', '.join(rev)}"] if rev else [])
                                      + ([f"Load Re {R:.2f} Ω: below {LOW_LOAD:g} Ω"] if self.low else [])))
        elif self.kind == "output":
            self.title.setPlainText(d.get("name", "Output"))
            self.sub.setPlainText((", ".join(d.get("drivers", [])) or "no driver: double-click")
                                  + (" · inverted" if d.get("invert") else ""))
        else:
            self.title.setPlainText(block_name(d) + ("  (bypassed)" if d.get("bypass") else ""))
            self.sub.setPlainText(dsp.describe(dict(d, bypass=False)))
        self.update()

    STACK = 5.0                                          # a group block: the cards behind it, offset

    def is_group(self) -> bool:
        return self.kind == "output" and len(self.data.get("drivers", [])) > 1

    PORT_REACH = PORT_R * 1.5 + 2                        # the port circles (a hot input 1.5 x PORT_R) past the sides

    def boundingRect(self):
        """The block, the port circles on its sides and a group's stack of cards: what paint() draws (a drag left
        the ports' trail on screen, VM 11.11, R16)."""
        r = super().boundingRect().adjusted(-self.PORT_REACH if self.in_port is not None else 0, 0,
                                            self.PORT_REACH if self.out_ports else 0, 0)   # only sides with ports
        return r.adjusted(0, 0, 2 * self.STACK, 2 * self.STACK) if self.is_group() else r

    def paint(self, painter, option, widget=None):
        sel = self.isSelected()
        self.setBrush(QBrush(QColor(theme.NODE)))
        self.title.setDefaultTextColor(QColor(theme.NODE_TXT))
        self.sub.setDefaultTextColor(QColor(theme.NODE_SUB))
        if self.is_group():                              # several drivers on one channel: a stack of cards
            painter.setPen(QPen(QColor(theme.NODE_EDGE), 1.0))
            painter.setBrush(QBrush(QColor(theme.NODE)))
            for k in (2, 1):
                painter.drawRect(self.rect().translated(k * self.STACK, k * self.STACK))
        hot = getattr(self, "group_hot", False)          # an output dragged onto this one would join it
        self.setPen(QPen(QColor(theme.ACC if (sel or hot) else theme.NODE_EDGE), 3.0 if hot else 2.0 if sel else 1.2))
        from PySide6.QtWidgets import QStyle, QStyleOptionGraphicsItem   # the selection shows as the border, not
        option = QStyleOptionGraphicsItem(option)        # a dashed box around the bounding rect (the ports, a
        option.state &= ~QStyle.State_Selected           # group's stack)
        super().paint(painter, option, widget)
        if hot:
            c = QColor(theme.ACC)
            c.setAlpha(50)
            painter.fillRect(self.rect(), c)
        painter.setPen(QPen(QColor(theme.PORT_EDGE), 1))
        painter.setBrush(QBrush(QColor(theme.PORT)))
        if self.in_port is not None:
            if getattr(self, "hot", False):              # the wire being dragged would connect here
                painter.setPen(QPen(QColor(theme.ACC), 2))
                painter.setBrush(QBrush(QColor(theme.ACC)))
                painter.drawEllipse(self.in_port, PORT_R * 1.5, PORT_R * 1.5)
                painter.setPen(QPen(QColor(theme.PORT_EDGE), 1))
                painter.setBrush(QBrush(QColor(theme.PORT)))
            else:
                painter.drawEllipse(self.in_port, PORT_R, PORT_R)
        f = QFont()
        f.setPointSizeF(6.5)
        painter.setFont(f)
        for name, pt in self.out_ports.items():
            painter.drawEllipse(pt, PORT_R, PORT_R)
            if name:
                painter.setPen(QPen(QColor(theme.NODE_SUB)))
                painter.drawText(QRectF(pt.x() - 40, pt.y() - 7, 32, 14), Qt.AlignRight | Qt.AlignVCenter, name)
                painter.setPen(QPen(QColor(theme.PORT_EDGE), 1))

    def port_at(self, scene_pos) -> tuple | None:
        """("in", "") or ("out", port name) under a scene point (with a little slack)."""
        p = self.mapFromScene(scene_pos)
        for name, pt in self.out_ports.items():
            if (p - pt).manhattanLength() <= PORT_R * 2.4:
                return "out", name
        if self.in_port is not None and (p - self.in_port).manhattanLength() <= PORT_R * 2.4:
            return "in", ""
        return None

    def out_ref(self, port="") -> str:
        return f"{self.nid}:{port}" if port else self.nid

    def scene_port(self, which, port=""):
        return self.mapToScene(self.in_port if which == "in" else self.out_ports.get(port, QPointF(NODE_W, NODE_H / 2)))

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged:
            self.ed.update_wires()
        return super().itemChange(change, value)

    def mouseDoubleClickEvent(self, ev):
        self.ed.edit_requested.emit(self.nid)
        ev.accept()


class WireItem(QGraphicsPathItem):
    def __init__(self, src_ref: str, dst: str):
        super().__init__()
        self.src, self.dst = src_ref, dst
        self.setFlags(QGraphicsItem.ItemIsSelectable)
        self.setZValue(-1)
        self.setAcceptHoverEvents(True)
        self._hover = False

    def set_ends(self, a: QPointF, b: QPointF):
        p = QPainterPath(a)
        dx = max(40.0, abs(b.x() - a.x()) * 0.5)
        p.cubicTo(a + QPointF(dx, 0), b - QPointF(dx, 0), b)
        self.setPath(p)

    def shape(self):
        st = QPainterPathStroker()
        st.setWidth(12)
        return st.createStroke(self.path())

    def paint(self, painter, option, widget=None):
        col = theme.ACC if (self.isSelected() or self._hover) else theme.WIRE
        painter.setPen(QPen(QColor(col), 2.4 if (self.isSelected() or self._hover) else 1.6))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(self.path())

    def hoverEnterEvent(self, ev):
        self._hover = True
        self.update()

    def hoverLeaveEvent(self, ev):
        self._hover = False
        self.update()


class _Scene(QGraphicsScene):
    def __init__(self, editor):
        super().__init__()
        self.ed = editor
        self._drag = None                                # (node, port, temp path) while wiring
        self._moved = False
        self.setBackgroundBrush(QBrush(QColor(theme.CANVAS)))

    def drawBackground(self, painter, rect):
        super().drawBackground(painter, rect)
        painter.setBrush(QBrush(QColor(theme.CANVAS)))
        painter.setPen(Qt.NoPen)
        painter.drawRect(rect)
        painter.setPen(QPen(QColor(theme.CANVAS_GRID), 1))
        step = 20
        left, top = int(rect.left()) - int(rect.left()) % step, int(rect.top()) - int(rect.top()) % step
        x = left
        while x < rect.right():
            painter.drawLine(x, rect.top(), x, rect.bottom())
            x += step
        y = top
        while y < rect.bottom():
            painter.drawLine(rect.left(), y, rect.right(), y)
            y += step

    def mousePressEvent(self, ev):
        pos = ev.scenePos()
        if ev.button() == Qt.LeftButton and self.ed.armed:          # a block picked in the palette: place it here
            self.ed.place(self.ed.armed, pos)
            ev.accept()
            return
        if ev.button() == Qt.LeftButton:
            for it in self.items(pos):
                if isinstance(it, NodeItem):
                    hit = it.port_at(pos)
                    if hit and hit[0] == "out":
                        tmp = QGraphicsPathItem()
                        tmp.setPen(QPen(QColor(theme.ACC), 1.6, Qt.DashLine))
                        self.addItem(tmp)
                        self._drag = (it, hit[1], tmp)
                        ev.accept()
                        return
                    break
        self._moved = False
        self._press = next((it for it in self.items(pos) if isinstance(it, NodeItem)), None) \
            if ev.button() == Qt.LeftButton else None
        super().mousePressEvent(ev)

    def _group_target(self, pos):
        """While an output block is dragged: the other output under the cursor, which it would join (lit)."""
        p = getattr(self, "_press", None)
        tgt = None
        if p is not None and p.kind == "output":
            moving = {it for it in self.selectedItems() if isinstance(it, NodeItem)} | {p}
            tgt = next((it for it in self.items(pos) if isinstance(it, NodeItem) and it.kind == "output"
                        and it not in moving), None)
        for it in self.ed.nodes.values():
            hot = it is tgt
            if getattr(it, "group_hot", False) != hot:
                it.group_hot = hot
                it.update()
        return tgt

    SNAP_PX = 22                                          # a wire dropped this close to an input connects to it

    def _nearest_in(self, pos, exclude=None):
        """The node whose input port is nearest `pos` within SNAP_PX on screen (VM 03.11.26: a drop just beside the
        small port circle did not connect)."""
        views = self.views()
        k = abs(views[0].transform().m11()) if views else 1.0
        tol = self.SNAP_PX / max(k, 1e-6)
        best = None
        for it in self.items():
            if isinstance(it, NodeItem) and it is not exclude and it.in_port is not None:
                d = it.scene_port("in", "") - pos
                dist = (d.x() ** 2 + d.y() ** 2) ** 0.5
                if dist <= tol and (best is None or dist < best[0]):
                    best = (dist, it)
        return best[1] if best else None

    def mouseMoveEvent(self, ev):
        if self._drag is not None:
            node, port, tmp = self._drag
            a, b = node.scene_port("out", port), ev.scenePos()
            tgt = self._nearest_in(b, node)
            for it in self.items():                       # the port the wire would connect to lights up
                if isinstance(it, NodeItem):
                    hot = it is tgt
                    if getattr(it, "hot", False) != hot:
                        it.hot = hot
                        it.update()
            if tgt is not None:
                b = tgt.scene_port("in", "")
            p = QPainterPath(a)
            p.cubicTo(a + QPointF(40, 0), b - QPointF(40, 0), b)
            tmp.setPath(p)
            ev.accept()
            return
        if ev.buttons() & Qt.LeftButton:
            self._moved = True
        super().mouseMoveEvent(ev)
        if ev.buttons() & Qt.LeftButton:
            self._group_target(ev.scenePos())

    def mouseReleaseEvent(self, ev):
        if self._drag is not None:
            node, port, tmp = self._drag
            self._drag = None
            self.removeItem(tmp)
            tgt = self._nearest_in(ev.scenePos(), node)
            if tgt is None:                               # anywhere on a block's body: its input
                tgt = next((it for it in self.items(ev.scenePos()) if isinstance(it, NodeItem) and it is not node
                            and it.in_port is not None), None)
            for it in self.items():
                if isinstance(it, NodeItem) and getattr(it, "hot", False):
                    it.hot = False
                    it.update()
            if tgt is not None:
                self.ed.connect(node.out_ref(port), tgt.nid)
            ev.accept()
            return
        tgt = self._group_target(ev.scenePos()) if self._moved else None
        moving = [it.nid for it in self.selectedItems() if isinstance(it, NodeItem) and it.kind == "output"]
        p = getattr(self, "_press", None)
        self._press = None
        if tgt is not None and p is not None:            # an output dropped onto another: one group
            tgt.group_hot = False
            self._moved = False
            super().mouseReleaseEvent(ev)
            self.ed.group_outputs([tgt.nid] + [n for n in [p.nid] + moving if n != tgt.nid])
            return
        super().mouseReleaseEvent(ev)
        if self._moved:
            self._moved = False
            self.ed.store_positions()

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasFormat(MIME):
            ev.acceptProposedAction()
            self._ghost_at(bytes(ev.mimeData().data(MIME)).decode(), ev.scenePos())

    def dragMoveEvent(self, ev):
        if ev.mimeData().hasFormat(MIME):
            ev.acceptProposedAction()
            self._ghost_at(bytes(ev.mimeData().data(MIME)).decode(), ev.scenePos())

    def dragLeaveEvent(self, ev):
        self._ghost_off()
        super().dragLeaveEvent(ev)

    def dropEvent(self, ev):
        if ev.mimeData().hasFormat(MIME):
            self._ghost_off()
            self.ed.place(bytes(ev.mimeData().data(MIME)).decode(), ev.scenePos())
            ev.acceptProposedAction()

    def _ghost_at(self, key, pos):
        """While a block is dragged in from the list: its outline under the cursor from the first move, and the wire
        it would go into lit (VM 04.11: no sign of the drop until the button was let go)."""
        g = getattr(self, "_ghost", None)
        if g is None:
            g = QGraphicsRectItem(0, 0, NODE_W, NODE_H)
            pen = QPen(QColor(theme.ACC), 1.6)
            pen.setStyle(Qt.DashLine)
            g.setPen(pen)
            c = QColor(theme.ACC)
            c.setAlpha(40)
            g.setBrush(QBrush(c))
            g.setZValue(10)
            t = QGraphicsTextItem(g)
            t.setDefaultTextColor(QColor(theme.TXT))
            t.setPos(8, 6)
            g._label = t
            self.addItem(g)
            self._ghost = g
        g._label.setPlainText({"input": "Input", "output": "Output"}.get(key, dsp.BLOCK_TYPES.get(key, key)))
        g.setPos(pos.x() - NODE_W / 2, pos.y() - NODE_H / 2)
        w = self.ed.wire_at(pos)
        old = getattr(self, "_ghost_wire", None)
        if old is not w:
            if old is not None:
                old._hover = False
                old.update()
            if w is not None:
                w._hover = True
                w.update()
            self._ghost_wire = w

    def _ghost_off(self):
        g = getattr(self, "_ghost", None)
        if g is not None:
            self.removeItem(g)
            self._ghost = None
        w = getattr(self, "_ghost_wire", None)
        if w is not None:
            w._hover = False
            w.update()
            self._ghost_wire = None


class _View(QGraphicsView):
    """The canvas: no scroll bars; middle-button drag pans, the wheel zooms at the cursor, F fits (as in CAD)."""
    ZOOM = (0.1, 6.0)

    def __init__(self, scene, editor):
        super().__init__(scene)
        self.ed = editor
        self.setRenderHints(self.renderHints())
        from PySide6.QtGui import QPainter
        self.setRenderHint(QPainter.Antialiasing)
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self.setAcceptDrops(True)
        self.setTransformationAnchor(QGraphicsView.NoAnchor)    # zoom at the cursor: SignalEditor.zoom_at
        self.setResizeAnchor(QGraphicsView.NoAnchor)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._pan = None                                 # the last viewport point while the middle button pans

    def wheelEvent(self, ev):
        s = abs(self.transform().m11()) or 1.0
        k = 1.15 if ev.angleDelta().y() > 0 else 1 / 1.15
        k = min(max(s * k, self.ZOOM[0]), self.ZOOM[1]) / s
        if abs(k - 1.0) > 1e-9:
            self.ed.zoom_at(k, ev.position().toPoint())
        ev.accept()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MiddleButton:
            self._pan = ev.position().toPoint()
            self.viewport().setCursor(Qt.ClosedHandCursor)
            ev.accept()
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._pan is not None:
            p = ev.position().toPoint()
            d, self._pan = p - self._pan, p
            k = abs(self.transform().m11()) or 1.0       # free pan: the scene rect grows to where the hand goes
            vis = self.mapToScene(self.viewport().rect()).boundingRect().translated(-d.x() / k, -d.y() / k)
            sc = self.scene()
            sc.setSceneRect(sc.sceneRect().united(vis))
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - d.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - d.y())
            ev.accept()
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self._pan is not None and ev.button() == Qt.MiddleButton:
            self._pan = None
            self.viewport().setCursor(Qt.CrossCursor if self.ed.armed else Qt.ArrowCursor)
            self.ed.update_scene_rect()                  # back to the blocks plus margin and what is on screen
            ev.accept()
            return
        super().mouseReleaseEvent(ev)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.ed.update_scene_rect()

    def event(self, ev):
        if ev.type() == QEvent.ShortcutOverride and ev.key() == Qt.Key_F and not ev.modifiers():
            ev.accept()                                  # F: fit the chain, not the hidden 3D view
            return True
        return super().event(ev)

    def keyPressEvent(self, ev):
        if ev.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            self.ed.delete_selected()
            return
        if ev.key() == Qt.Key_F and not ev.modifiers():
            self.ed.fit()
            return
        if ev.key() == Qt.Key_Escape:
            if self.ed.armed:
                self.ed.arm(None)
            else:
                self.scene().clearSelection()
            return
        if ev.key() in (Qt.Key_Return, Qt.Key_Enter):
            sel = [i for i in self.scene().selectedItems() if isinstance(i, NodeItem)]
            if sel:
                self.ed.edit_requested.emit(sel[0].nid)
            return
        super().keyPressEvent(ev)

    def contextMenuEvent(self, ev):
        it = next((i for i in self.items(ev.pos()) if isinstance(i, (NodeItem, WireItem))), None)
        if it is None:
            return
        if not it.isSelected():
            self.scene().clearSelection()
            it.setSelected(True)
        m = QMenu(self)
        if isinstance(it, NodeItem):
            m.addAction("Edit...", lambda: self.ed.edit_requested.emit(it.nid))
            if it.kind == "block":
                m.addAction("Bypass" if not it.data.get("bypass") else "Bypass off", lambda: self.ed.toggle_bypass(it.nid))
            outs = [i.nid for i in self.scene().selectedItems() if isinstance(i, NodeItem) and i.kind == "output"]
            if it.kind == "output" and len(outs) > 1:    # several amplifier channels into one group
                first = [it.nid] + [n for n in outs if n != it.nid]
                m.addAction("Group outputs", lambda: self.ed.group_outputs(first))
            if it.kind == "output" and it.is_group():
                m.addAction("Ungroup", lambda: self.ed.ungroup(it.nid))
        m.addAction("Delete", self.ed.delete_selected)
        m.exec(ev.globalPos())


class _Palette(QTreeWidget):
    """The blocks, grouped; drag one onto the canvas, or click it and then click the canvas."""

    def __init__(self, editor):
        super().__init__()
        self.ed = editor
        self.setHeaderHidden(True)
        self.setDragEnabled(True)
        self.setRootIsDecorated(True)
        self.setFixedWidth(170)
        for group, items in PALETTE:
            g = QTreeWidgetItem(self, [group])
            g.setFlags(Qt.ItemIsEnabled)
            f = g.font(0)
            f.setBold(True)
            g.setFont(0, f)
            for key, text in items:
                it = QTreeWidgetItem(g, [text])
                it.setData(0, Qt.UserRole, key)
            g.setExpanded(True)
        self.itemClicked.connect(lambda it, _c: it.data(0, Qt.UserRole) and self.ed.arm(it.data(0, Qt.UserRole)))

    def mimeData(self, items):
        from PySide6.QtCore import QMimeData
        md = QMimeData()
        key = items[0].data(0, Qt.UserRole) if items else None
        if key:
            md.setData(MIME, key.encode())
        return md

    def mimeTypes(self):
        return [MIME]


# ---- the editor -------------------------------------------------------------------------------------
class SignalEditor(QWidget):
    """The chain as a graph. `changed(signal, text)` asks the window for one undo step; `edit_requested(id)` opens
    the block's docked tool."""
    changed = Signal(dict, str)
    edit_requested = Signal(str)

    def __init__(self):
        super().__init__()
        self.sig = None
        self.armed = None
        self.re_of = lambda: {}                          # {driver: Re [ohm]} for a group's load (the window sets it)
        self.nodes, self.wires = {}, []
        self._drawn = {}                                 # node positions as last loaded (what a drag moved)
        self._newest = None                              # the last placed block: drawn on top
        self._reveal = None          # [placed block, the block it feeds, its source]: selected, shown at next load
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(4)
        left = QVBoxLayout()
        left.addWidget(QLabel("<b>Blocks</b>"))
        self.palette = _Palette(self)
        left.addWidget(self.palette, 1)
        self.hint = QLabel("Drag onto a wire to insert, onto empty space to place. Or click, then click the canvas.")
        self.group_hint = QLabel("Drop an Out block on another to share a channel.")
        self.nav_hint = QLabel("Middle drag: pan. Wheel: zoom. F: fit.")
        for lab in (self.hint, self.group_hint, self.nav_hint):
            lab.setWordWrap(True)
            lab.setFixedWidth(170)
            lab.setStyleSheet(f"color:{theme.TXT2};")
            left.addWidget(lab)
        h.addLayout(left)
        right = QVBoxLayout()
        bar = QHBoxLayout()
        for icon, tip, fn in (("fit-to-screen", "Fit the chain in the view (F)", self.fit),
                              ("sort-variant", "Arrange the blocks left to right", self.arrange)):
            b = QToolButton()
            theme.set_icon(b, icon)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            bar.addWidget(b)
        self.status = QLabel("")
        self.status.setStyleSheet(f"color:{theme.TXT2};")
        bar.addWidget(self.status, 1)
        right.addLayout(bar)
        self.scene = _Scene(self)
        self.view = _View(self.scene, self)
        self.scene.selectionChanged.connect(self._restack)
        right.addWidget(self.view, 1)
        h.addLayout(right, 1)

    # ---- model ----------------------------------------------------------------------------------
    def load(self, sig: dict | None, keep_view=True):
        """Show a chain (a copy); positions from the blocks, else arranged."""
        sel = {i.nid for i in self.scene.selectedItems() if isinstance(i, NodeItem)}
        self.sig = copy.deepcopy(sig or dsp.direct([]))
        self.nodes, self.wires = {}, []
        self.scene.clear()
        self.scene._ghost = self.scene._ghost_wire = None
        pos = self._layout()
        stored = {x["id"]: x["pos"] for k in ("inputs", "blocks", "outputs") for x in self.sig.get(k, [])
                  if x.get("pos")}
        if stored:                                       # placed blocks kept clear of each other (an older file),
            pos = {**pos, **{k: tuple(v) for k, v in stored.items()}}       # blocks without a place clear of them
            self._clear_overlap(pos, [k for k in pos if k in stored] + [k for k in pos if k not in stored])
        for i in self.sig.get("inputs", []):
            self._add_node(i["id"], "input", i, pos)
        for b in self.sig.get("blocks", []):
            self._add_node(b["id"], "block", b, pos)
        for o in self.sig.get("outputs", []):
            self._add_node(o["id"], "output", o, pos)
        for src, dst in self.sig.get("wires", []):
            if src.partition(":")[0] in self.nodes and dst in self.nodes:
                w = WireItem(src, dst)
                self.scene.addItem(w)
                self.wires.append(w)
        self.update_wires()
        if self._reveal and self._reveal[0] in self.nodes:      # a placed block: the selection, as in node editors
            sel = {self._reveal[0]}
        for nid in sel:
            if nid in self.nodes:
                self.nodes[nid].setSelected(True)
        self._drawn = {k: (n.pos().x(), n.pos().y()) for k, n in self.nodes.items()}
        self._restack()
        self.update_scene_rect()
        self._show(self._reveal)
        self._reveal = None
        mode = self.sig.get("mode", "digital")
        nb = len(self.sig.get('blocks', []))
        self.status.setText(f"{nb} block{'' if nb == 1 else 's'} · "
                            + (f"digital {float(self.sig.get('fs', 48000)) / 1000:g} kHz" if mode == "digital" else "analog")
                            + (" · bypassed" if self.sig.get("bypass") else ""))
        if not keep_view:
            self.fit()

    def _add_node(self, nid, kind, data, pos):
        n = NodeItem(self, nid, kind, data)
        p = pos.get(nid) or data.get("pos") or (40, 40)
        n.setPos(QPointF(float(p[0]), float(p[1])))
        self.scene.addItem(n)
        self.nodes[nid] = n

    GRID_FROM, GRID_ROWS = 4, 3                          # more outputs than GRID_FROM: a grid of GRID_ROWS rows

    def _layout(self) -> dict:
        """Depth (longest path from an input) left to right, the branches top to bottom; more than GRID_FROM
        outputs in columns of GRID_ROWS."""
        into = {}
        for src, dst in self.sig.get("wires", []):
            into.setdefault(dst, []).append(src.partition(":")[0])
        depth = {}

        def d(nid, seen=()):
            if nid in depth:
                return depth[nid]
            if nid in seen:
                return 0
            ins = into.get(nid, [])
            depth[nid] = 0 if not ins else 1 + max(d(x, seen + (nid,)) for x in ins)
            return depth[nid]
        ids = ([i["id"] for i in self.sig.get("inputs", [])] + [b["id"] for b in self.sig.get("blocks", [])]
               + [o["id"] for o in self.sig.get("outputs", [])])
        for nid in ids:
            d(nid)
        outs = {o["id"] for o in self.sig.get("outputs", [])}
        last = max([depth.get(n, 0) for n in ids if n not in outs] + [0]) + 1
        outl = [o["id"] for o in self.sig.get("outputs", [])]
        grid = len(outl) > self.GRID_FROM                # many outputs: columns of GRID_ROWS (3 x 3 for nine, VM
        orow = {o: (i % self.GRID_ROWS if grid else i) for i, o in enumerate(outl)}   # 11.11, R15); the wires
        for i, o in enumerate(outl):                     # to the later columns run under the blocks
            depth[o] = max(depth.get(o, 0), last) + (i // self.GRID_ROWS if grid else 0)
        # rows: each output its own row, each block in the row of the outputs it feeds (their mean): a branch stays
        # level with its output and a wire never runs behind a block of another branch
        succ = {}
        for src, dst in self.sig.get("wires", []):
            succ.setdefault(src.partition(":")[0], []).append(dst)
        reach = {}

        def r(nid, seen=()):
            if nid in reach:
                return reach[nid]
            if nid in outl:
                reach[nid] = {orow[nid]}
                return reach[nid]
            out = set()
            for x in succ.get(nid, []):
                if x not in seen:
                    out |= r(x, seen + (nid,))
            reach[nid] = out
            return out
        pos, used = {}, {}
        for nid in ids:
            rows = r(nid)
            row = sum(rows) / len(rows) if rows else (max(orow.values()) + 1 if orow else 0)
            k = depth.get(nid, 0)
            while any(abs(row - u) < 0.6 for u in used.get(k, [])):
                row += 1.0
            used.setdefault(k, []).append(row)
            pos[nid] = (30 + k * (NODE_W + 50), 30 + row * (NODE_H + 40))
        return pos

    def update_wires(self):
        for w in self.wires:
            sid, _, port = w.src.partition(":")
            a, b = self.nodes.get(sid), self.nodes.get(w.dst)
            if a is not None and b is not None:
                w.set_ends(a.scene_port("out", port), b.scene_port("in"))

    def _restack(self):
        """The selected blocks on top, then the newest; the rest in the order they were added."""
        try:
            for nid, n in self.nodes.items():
                n.setZValue(2.0 if n.isSelected() else 1.0 if nid == self._newest else 0.0)
        except RuntimeError:                             # the scene being cleared
            pass

    def _content_rect(self) -> QRectF | None:
        """The blocks and wires (not the drag outline or a wire being drawn)."""
        r = None
        for it in list(self.nodes.values()) + self.wires:
            b = it.sceneBoundingRect()
            r = b if r is None else r.united(b)
        return r

    def update_scene_rect(self, keep_visible=True):
        """The scene rect: the blocks plus one viewport of margin each side (in scene units), and what is on screen
        now so the view never jumps. Set explicitly, so it shrinks again and the drag outline never grows it."""
        v = self.view
        k = abs(v.transform().m11()) or 1.0
        vw, vh = v.viewport().width() / k, v.viewport().height() / k
        r = self._content_rect() or QRectF(0, 0, NODE_W, NODE_H)
        r = r.adjusted(-vw, -vh, vw, vh)
        if keep_visible:
            r = r.united(v.mapToScene(v.viewport().rect()).boundingRect())
        self.scene.setSceneRect(r)

    def _show(self, ids):
        """Scroll as little as needed, the zoom kept, so a placed block is in view: the whole chain when it fits at
        this zoom, else the block with the blocks it feeds and is fed from, else with the one it feeds, else alone."""
        ids = [i for i in (ids or []) if i in self.nodes]
        if not ids:
            return
        seen = self.view.mapToScene(self.view.viewport().rect()).boundingRect()
        if len(ids) == 1 and seen.intersects(self.nodes[ids[0]].sceneBoundingRect()):
            return                                       # a placed block partly in view: the view stays (VM 12.11
        #                                                  U5: no jumps while stacking blocks; fitted once on creation)
        if len(ids) > 1 and all(seen.contains(self.nodes[i].sceneBoundingRect()) for i in ids):
            return                                       # an insert with its neighbours in view: stays (B-089: the
        k = abs(self.view.transform().m11()) or 1.0     # U5 rule kept the pushed downstream block off screen)
        vp = self.view.viewport().rect()

        def box(ns):
            r = None
            for n in ns:
                b = self.nodes[n].sceneBoundingRect()
                r = b if r is None else r.united(b)
            return r
        for r in (self._content_rect(), box(ids[:3]), box(ids[:2]), box(ids[:1])):
            sx, sy = vp.width() - 4 - r.width() * k, vp.height() - 4 - r.height() * k
            if sx >= 0 and sy >= 0:                      # fits: margins up to 30 px, less when tight
                break
        self.view.ensureVisible(r, int(min(30, max(sx, 0) / 2)), int(min(30, max(sy, 0) / 2)))

    def zoom_at(self, k: float, vp_pos):
        """Zoom by k with the scene point under `vp_pos` (viewport) kept under it."""
        v = self.view
        anchor = v.mapToScene(vp_pos)
        v.scale(k, k)
        s = abs(v.transform().m11()) or 1.0
        vp = v.viewport().rect()
        half = QPointF(vp.width() / 2.0, vp.height() / 2.0)
        c = anchor + (half - QPointF(vp_pos)) / s
        self.update_scene_rect(keep_visible=False)
        self.scene.setSceneRect(self.scene.sceneRect().united(QRectF(c - half / s, c + half / s)))
        v.centerOn(c)

    def view_state(self) -> tuple:
        """(zoom, scene point at the middle of the view): the view a project's chain comes back with."""
        v = self.view
        c = v.mapToScene(v.viewport().rect()).boundingRect().center()   # (QRect.center() is half a pixel short)
        return abs(v.transform().m11()) or 1.0, (c.x(), c.y())

    def set_view_state(self, st) -> None:
        k, (cx, cy) = st
        v = self.view
        v.setTransform(QTransform.fromScale(k, k))
        c = QPointF(cx, cy)
        vp = v.viewport().rect()
        half = QPointF(vp.width() / 2.0, vp.height() / 2.0) / k
        self.update_scene_rect(keep_visible=False)
        self.scene.setSceneRect(self.scene.sceneRect().united(QRectF(c - half, c + half)))
        v.centerOn(c)

    FIT_MIN = 0.85                                       # a fit never shrinks the titles below readable (VM 09.11)

    def fit(self):
        """The whole chain in view, between FIT_MIN and 1.4; a chain larger than that (nine outputs) is shown from
        its input, the rest a scroll away."""
        r = self._content_rect()
        if r is None:
            return
        r = r.adjusted(-30, -30, 30, 30)
        vp = self.view.viewport().rect()
        k = min((vp.width() - 4) / r.width(), (vp.height() - 4) / r.height())
        k = min(max(k, self.FIT_MIN), 1.4)               # small chains: not blown up
        self.view.setTransform(QTransform.fromScale(k, k))
        self.update_scene_rect(keep_visible=False)
        vw, vh = (vp.width() - 4) / k, (vp.height() - 4) / k
        c = r.center()
        ins = [n for n in self.nodes.values() if n.kind == "input"]
        a = ins[0].sceneBoundingRect() if ins else r
        x = r.left() + vw / 2 if r.width() > vw else c.x()     # anchored on the input: left edge, its height
        y = min(max(a.center().y(), r.top() + vh / 2), r.bottom() - vh / 2) if r.height() > vh else c.y()
        self.view.centerOn(QPointF(x, y))

    # ---- placement: nothing overlaps ---------------------------------------------------------------------
    def _positions(self) -> dict:
        """Every node where it is drawn now."""
        return {nid: (n.pos().x(), n.pos().y()) for nid, n in self.nodes.items()}

    @staticmethod
    def _clear_overlap(pos: dict, subjects) -> list:
        """Each subject (in order) nudged to the nearest free spot to the right or below, clear of every other node
        by CLEAR; returns the ones moved."""
        moved = []
        done = set(pos) - set(subjects)

        def hits(x, y):
            return any(abs(x - pos[o][0]) < NODE_W + CLEAR and abs(y - pos[o][1]) < NODE_H + CLEAR for o in done)
        for nid in subjects:
            if nid not in pos:
                continue
            x0, y0 = pos[nid]
            if hits(x0, y0):
                xs = [x0] + sorted({pos[o][0] + NODE_W + CLEAR for o in done if pos[o][0] + NODE_W + CLEAR > x0})
                ys = [y0] + sorted({pos[o][1] + NODE_H + CLEAR for o in done if pos[o][1] + NODE_H + CLEAR > y0})
                free = [(x, y) for x in xs for y in ys if not hits(x, y)]
                x, y = min(free, key=lambda q: ((q[0] - x0) ** 2 + (q[1] - y0) ** 2, q[1], q[0]))
                pos[nid] = (x, y)
                moved.append(nid)
            done.add(nid)
        return moved

    @staticmethod
    def _clear_group(pos: dict, group) -> bool:
        """Blocks moved together and dropped on others: the group shifted as one (their spacing kept) to the nearest
        free spot to the right or below; True when it moved."""
        group = [g for g in group if g in pos]
        rest = [o for o in pos if o not in group]

        def hits(dx, dy):
            return any(abs(pos[g][0] + dx - pos[o][0]) < NODE_W + CLEAR and abs(pos[g][1] + dy - pos[o][1])
                       < NODE_H + CLEAR for g in group for o in rest)
        if len(group) < 2 or not hits(0.0, 0.0):
            return False
        dxs = [0.0] + sorted({pos[o][0] + NODE_W + CLEAR - pos[g][0] for g in group for o in rest
                              if pos[o][0] + NODE_W + CLEAR > pos[g][0]})
        dys = [0.0] + sorted({pos[o][1] + NODE_H + CLEAR - pos[g][1] for g in group for o in rest
                              if pos[o][1] + NODE_H + CLEAR > pos[g][1]})
        dx, dy = min(((x, y) for x in dxs for y in dys if not hits(x, y)), key=lambda q: (q[0] ** 2 + q[1] ** 2,
                                                                                        q[1], q[0]))
        for g in group:
            pos[g] = (pos[g][0] + dx, pos[g][1] + dy)
        return True

    @staticmethod
    def _downstream(s: dict, start: str) -> list:
        """`start` and every node fed from it."""
        succ = {}
        for src, dst in s.get("wires", []):
            succ.setdefault(src.partition(":")[0], []).append(dst)
        out, todo = [], [start]
        while todo:
            n = todo.pop()
            if n not in out:
                out.append(n)
                todo += succ.get(n, [])
        return out

    def _insert_place(self, s: dict, w, pos: dict) -> tuple:
        """As node editors insert into a link: the new block at the wire's middle (right of its source, level with
        its destination when that is within a row); the wire's downstream nodes, moved ones too, pushed right by one
        column when they would overlap it (offsets kept)."""
        mid = w.path().pointAtPercent(0.5)
        x, y = mid.x() - NODE_W / 2, mid.y() - NODE_H / 2
        src = w.src.partition(":")[0]
        if src in pos:
            x = max(x, pos[src][0] + NODE_W + GAP_X)
        if w.dst in pos and abs(y - pos[w.dst][1]) < NODE_H + GAP_Y:     # level with the block it feeds
            y = pos[w.dst][1]
        down = [d for d in self._downstream(s, w.dst) if d in pos and d != src]
        if any(abs(x - pos[d][0]) < NODE_W + GAP_X and abs(y - pos[d][1]) < NODE_H + CLEAR for d in down):
            for d in down:
                pos[d] = (pos[d][0] + NODE_W + GAP_X, pos[d][1])
        return (x, y), down

    @staticmethod
    def _store(s: dict, pos: dict, moved=()):
        """Every node's place into the chain (pinned: nothing jumps at the next change); `moved`: placed by the
        user."""
        for k in ("inputs", "blocks", "outputs"):
            for x in s.get(k, []):
                if x["id"] in pos:
                    x["pos"] = [round(float(pos[x["id"]][0]), 1), round(float(pos[x["id"]][1]), 1)]
                    if x["id"] in moved:
                        x["moved"] = True

    def _pin(self, s: dict) -> dict:
        """B-221: every node of the chain `s` that has no place yet keeps the one it is drawn at, so an edit (a group,
        a delete, a wire, a bypass) moves no other block. Before, they were laid out again at every change: the Out
        blocks moved after the first layout (VM 27.11, image 27). Arrange still lays them all out."""
        pos = self._positions()
        for k in ("inputs", "blocks", "outputs"):
            for x in s.get(k, []):
                if not x.get("pos") and x["id"] in pos:
                    x["pos"] = [round(float(pos[x["id"]][0]), 1), round(float(pos[x["id"]][1]), 1)]
        return s

    def arrange(self):
        s = copy.deepcopy(self.sig)
        for k in ("inputs", "blocks", "outputs"):
            for x in s.get(k, []):
                x.pop("pos", None)
                x.pop("moved", None)
        self.changed.emit(s, "Arrange the signal chain")

    # ---- edits (each one undo step) ------------------------------------------------------------------
    def arm(self, key):
        """A block picked in the palette: the next click on the canvas places it (Esc: none)."""
        self.armed = key
        self.view.viewport().setCursor(Qt.CrossCursor if key else Qt.ArrowCursor)
        if not key:
            self.palette.clearSelection()

    def _new_id(self, prefix):
        used = set(self.nodes) | {b["id"] for b in self.sig.get("blocks", [])}
        k = 1
        while f"{prefix}{k}" in used:
            k += 1
        return f"{prefix}{k}"

    def wire_at(self, scene_pos):
        for it in self.scene.items(scene_pos):
            if isinstance(it, WireItem):
                return it
        return None

    def place(self, key: str, scene_pos: QPointF):
        """A new block (or input / output) at a point; on a wire: inserted into it. Nothing ends under another
        block; the others stay where they are drawn."""
        self.arm(None)
        s = copy.deepcopy(self.sig)
        pos = self._positions()
        xy = (float(scene_pos.x() - NODE_W / 2), float(scene_pos.y() - NODE_H / 2))
        if key in ("input", "output"):
            nid = self._new_id("in" if key == "input" else "out")
            if key == "input":
                s.setdefault("inputs", []).append(dict(id=nid, name=f"Input {len(s['inputs']) + 1}"))
            else:
                s.setdefault("outputs", []).append(dict(id=nid, name=f"Out {len(s['outputs']) + 1}", drivers=[]))
            pos[nid] = xy
            self._clear_overlap(pos, [nid])
            self._store(s, pos, moved={nid})
            self._newest, self._reveal = nid, [nid]
            self.changed.emit(s, "Add an input" if key == "input" else "Add an output")
            return nid
        prefix = {"xo2": "xo", "xo3": "xo"}.get(key, key)
        nid = self._new_id(prefix)
        b = new_block(key, nid)
        s.setdefault("blocks", []).append(b)
        w = self.wire_at(scene_pos)
        what = dsp.BLOCK_TYPES.get(b["type"], b["type"])
        if w is None:                                   # placed on empty space: where it was dropped
            pos[nid] = xy
            self._clear_overlap(pos, [nid])
            self._store(s, pos, moved={nid})
            self._newest, self._reveal = nid, [nid]
            self.changed.emit(s, f"Add {what}")
            return nid
        pos[nid], down = self._insert_place(s, w, pos)  # insert into the wire: src -> new -> dst
        self._clear_overlap(pos, [nid] + down)
        self._store(s, pos, moved={nid})
        s["wires"] = [x for x in s["wires"] if not (x[0] == w.src and x[1] == w.dst)]
        s["wires"] += [[w.src, nid], [f"{nid}:{_ports_out(b)[0]}" if b["type"] == "xo" else nid, w.dst]]
        self._newest, self._reveal = nid, [nid, w.dst, w.src.partition(":")[0]]
        self.changed.emit(s, f"Insert {what}")
        return nid

    def connect(self, src_ref: str, dst: str):
        s = copy.deepcopy(self.sig)
        if [src_ref, dst] in s.get("wires", []):
            return
        s.setdefault("wires", []).append([src_ref, dst])
        try:
            dsp.chain_responses(s, [100.0])
        except ValueError as ex:                         # a loop
            self.status.setText(f"Not connected: {ex}")
            return
        self.changed.emit(self._pin(s), "Connect")

    def delete_selected(self):
        sel = self.scene.selectedItems()
        if not sel:
            return
        s = copy.deepcopy(self.sig)
        nodes = [i.nid for i in sel if isinstance(i, NodeItem)]
        wires = [(i.src, i.dst) for i in sel if isinstance(i, WireItem)]
        s["wires"] = [x for x in s["wires"] if (x[0], x[1]) not in wires]
        for nid in nodes:
            ins = [x[0] for x in s["wires"] if x[1] == nid]
            outs = [x[1] for x in s["wires"] if x[0].partition(":")[0] == nid]
            s["wires"] = [x for x in s["wires"] if x[1] != nid and x[0].partition(":")[0] != nid]
            if len(ins) == 1:                            # the wire closes: its input joins its outputs
                for dst in outs:
                    if [ins[0], dst] not in s["wires"]:
                        s["wires"].append([ins[0], dst])
            s["blocks"] = [b for b in s.get("blocks", []) if b["id"] != nid]
            s["outputs"] = [o for o in s.get("outputs", []) if o["id"] != nid]
            if len(s.get("inputs", [])) > 1:             # one input always stays
                s["inputs"] = [i for i in s["inputs"] if i["id"] != nid]
        self.changed.emit(self._pin(s), f"Delete {len(nodes) + len(wires)} item{'s' if len(nodes) + len(wires) != 1 else ''}")

    def group_outputs(self, ids: list):
        """Outputs into one group on the first one's channel (its wires, name, invert and wiring): the others'
        drivers join it in order, the others go with their wires. One undo step."""
        s = copy.deepcopy(self.sig)
        outs = {o["id"]: o for o in s.get("outputs", [])}
        ids = [i for i in dict.fromkeys(ids) if i in outs]
        if len(ids) < 2:
            return None
        order = list(outs)                               # the others in the chain's order (strings are consecutive
        ids = ids[:1] + sorted(ids[1:], key=order.index)  # drivers: Out 1-3 one string, not the click order)
        from ..engine import wiring
        tgt = outs[ids[0]]
        feed = lambda nid: sorted(x[0] for x in s.get("wires", []) if x[1] == nid)   # noqa: E731
        other_feed = [outs[i].get("name", i) for i in ids[1:] if feed(i) != feed(ids[0])]
        rev = set(tgt.get("reverse", []))
        for nid in ids[1:]:
            o = outs[nid]
            flip = bool(o.get("invert")) != bool(tgt.get("invert"))   # an inverted channel: its drivers reversed,
            for d in o.get("drivers", []):                            # so the polarity each driver had is kept
                if d in tgt.get("drivers", []):
                    continue
                tgt["drivers"] = list(tgt.get("drivers", [])) + [d]
                if (d in o.get("reverse", [])) != flip:
                    rev.add(d)
            s["wires"] = [x for x in s.get("wires", []) if x[1] != nid]
        s["outputs"] = [o for o in s["outputs"] if o["id"] not in ids[1:]]
        if rev:
            tgt["reverse"] = [d for d in tgt["drivers"] if d in rev]
        k0 = tgt.get("series")
        wiring.fit(tgt)                                  # series-parallel: equal strings (drivers per string snapped)
        names = ", ".join(outs[i].get("name", i) for i in ids[1:])
        self.changed.emit(self._pin(s), f"Group {names} into {tgt.get('name', ids[0])}")   # the view stays (R15: no re-fit)
        notes = []
        if other_feed:
            notes.append(f"{', '.join(other_feed)} had another feed. Now fed as {tgt.get('name', ids[0])}.")
        if tgt.get("wiring") == "sp" and tgt.get("series") != k0:
            notes.append(f"{tgt['series']} drivers per string for {len(tgt['drivers'])} drivers.")
        if notes:
            self.status.setText(" ".join(notes))
        return ids[0]

    def ungroup(self, nid: str):
        """A group back to one output per driver: the first driver stays, each other one gets its own output fed
        by the same wires, with the group's invert. One undo step."""
        s = copy.deepcopy(self.sig)
        o = next((x for x in s.get("outputs", []) if x["id"] == nid), None)
        if o is None or len(o.get("drivers", [])) < 2:
            return []
        ds = list(o["drivers"])
        rev = set(o.get("reverse", []))
        srcs = [x[0] for x in s.get("wires", []) if x[1] == nid]
        o["drivers"] = ds[:1]
        for k in ("wiring", "series", "reverse"):
            o.pop(k, None)
        ids = {x["id"] for x in s["outputs"]}
        names = {x.get("name") for x in s["outputs"]}
        new = []
        base = o.get("pos")
        for j, d in enumerate(ds[1:]):
            k = 1
            while f"out{k}" in ids or f"Out {k}" in names:
                k += 1
            ids.add(f"out{k}")
            names.add(f"Out {k}")
            n = dict(id=f"out{k}", name=f"Out {k}", drivers=[d])
            if o.get("invert"):
                n["invert"] = True
            if d in rev:                                 # a reversed driver on its own channel: the channel inverted
                n["invert"] = not n.get("invert", False)
            if base and o.get("moved"):                  # a placed group: the new outputs next to it, in columns
                c_, r_ = divmod(j + 1, self.GRID_ROWS)  # of GRID_ROWS (nine: 3 x 3, R15)
                n["pos"], n["moved"] = [base[0] + c_ * (NODE_W + 50), base[1] + r_ * (NODE_H + 20)], True
            s["outputs"].append(n)
            s["wires"] += [[src, n["id"]] for src in srcs]
            new.append(n["id"])
        if ds[0] in rev:
            o["invert"] = not o.get("invert", False)
        self.changed.emit(self._pin(s), f"Ungroup {o.get('name', nid)}")   # the view stays (R15: no re-fit)
        return new

    def toggle_bypass(self, nid):
        s = copy.deepcopy(self.sig)
        for b in s.get("blocks", []):
            if b["id"] == nid:
                b["bypass"] = not b.get("bypass")
        self.changed.emit(self._pin(s), "Bypass block")

    def store_positions(self):
        """After a drag of blocks: their places kept, any block dropped on another nudged clear (one undo step)."""
        pos = self._positions()
        moved = [nid for nid, p in pos.items()
                 if nid in self._drawn and abs(p[0] - self._drawn[nid][0]) + abs(p[1] - self._drawn[nid][1]) > 0.05]
        if not moved:
            return
        self._clear_group(pos, moved)                    # a group keeps its spacing; then each one clear
        self._clear_overlap(pos, moved)
        s = copy.deepcopy(self.sig)
        self._store(s, pos, moved=set(moved))
        self.changed.emit(s, "Move blocks")

    def scene_pos_of(self, nid, which="in", port="") -> QPointF:
        return self.nodes[nid].scene_port(which, port)
