"""3D model view: shaded / edges / wireframe display, standard views, section plane with filled cut,
click-to-pick of B-rep faces, and the hover-and-click picking the element dialogs use (edges, flat faces,
pieces of a section).  Display units are millimetres (the CAD convention)."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import SIGNAL, QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QSlider,
                               QToolButton, QWidget)
import vtkmodules.vtkInteractionStyle  # noqa: F401  (registers interactor styles)
import vtkmodules.vtkRenderingOpenGL2  # noqa: F401  (registers the OpenGL back end)
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPlane, vtkPolyData
from vtkmodules.vtkFiltersCore import vtkCleanPolyData, vtkCutter, vtkFeatureEdges, vtkPolyDataNormals, vtkStripper
from vtkmodules.vtkFiltersSources import vtkCylinderSource, vtkPlaneSource, vtkSphereSource
from vtkmodules.vtkRenderingFreeType import vtkVectorText
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkFiltersGeneral import vtkTransformFilter
from vtkmodules.vtkFiltersGeneral import vtkContourTriangulator
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkInteractionWidgets import vtkOrientationMarkerWidget
from vtkmodules.vtkRenderingAnnotation import vtkAxesActor, vtkCaptionActor2D  # noqa: F401
from vtkmodules.vtkRenderingCore import (vtkActor, vtkCellPicker, vtkFollower, vtkLight, vtkPolyDataMapper,
                                         vtkRenderer, vtkWindowToImageFilter)
from vtkmodules.vtkIOImage import vtkPNGWriter

from . import theme

VIEWS = {   # direction from the focal point to the camera, view-up (Y-up, as SolidWorks and Fusion export)
    "iso": ((1.0, 0.55, 1.3), (0, 1, 0)),
    "front": ((0, 0, 1), (0, 1, 0)),
    "back": ((0, 0, -1), (0, 1, 0)),
    "top": ((0, 1, 0), (0, 0, -1)),
    "bottom": ((0, -1, 0), (0, 0, 1)),
    "right": ((1, 0, 0), (0, 1, 0)),
    "left": ((-1, 0, 0), (0, 1, 0)),
}
# (right, up, front) axes of the model for each up axis: Y-up as SolidWorks / Fusion export, Z-up with front -Y
FRAMES = {1: ((1, 0, 0), (0, 1, 0), (0, 0, 1)), 2: ((1, 0, 0), (0, 0, 1), (0, -1, 0)), 0: ((0, 0, 1), (1, 0, 0), (0, 1, 0))}


def frame(up: int = 1, sign: int = 1) -> tuple:
    """(right, up, front) model axes for the up axis and its sign. Sign -1: a floor on the + side, the cabinet seen
    the right way up on it (B-305): up and right reversed, the front kept (a half turn about the front)."""
    r, u, f = (np.asarray(a, float) for a in FRAMES[up])
    return (r, u, f) if sign >= 0 else (-r, -u, f)


def up_name(up: int = 1, sign: int = 1) -> str:
    """"Z" or "-Z": the up axis with its sign."""
    return ("-" if sign < 0 else "") + "XYZ"[up]


def views(up: int = 1, sign: int = 1) -> dict:
    """VIEWS for a model with that up axis (0 = X, 1 = Y, 2 = Z) and sign (-1: up along the axis' - direction)."""
    R = np.array(frame(up, sign), float).T           # columns: right, up, front in model axes
    return {k: (tuple(R @ np.asarray(d, float)), tuple(R @ np.asarray(u, float))) for k, (d, u) in VIEWS.items()}


def _axis_name(v) -> str:
    k = int(np.argmax(np.abs(v)))
    return ("+" if v[k] > 0 else "-") + "xyz"[k]


# the standard views in SolidWorks' order, Ctrl+1..7 in the window (Ctrl+8 Normal to)
VIEW_ORDER = ("front", "back", "left", "right", "top", "bottom", "iso")
VIEW_TEXT = {"iso": "Isometric", **{k: k.capitalize() for k in VIEW_ORDER if k != "iso"}}
HUD_TIPS = {  # the view bar's buttons: name, what it does; the tip reads 'Name (shortcut): what it does', the
    #           shortcut taken from the window's action (ModelView.set_button_actions)
    "fit": ("Fit all", ""),
    "iso": ("Isometric", "standard views from the arrow"),
    "normal": ("Normal to", "the selected face. Again: reverse. No face: Top"),
    "persp": ("Perspective", "parallel projection when off"),
    "shaded_edges": ("Shaded with edges", ""),
    "shaded": ("Shaded", ""),
    "wireframe": ("Wireframe", "B-rep edges"),
    "section": ("Section", "a face or standard plane. Again: remove it"),
    "origin": ("Origin and axes", ""),
    "paths": ("Paths", "centrelines in the tree's colours. The arrow menu adds pressure or velocity"),
    "hidden": ("Hidden faces", "Alt+click a face to hide it. Click to show all again"),
}


def iso_reference(build, definition, centre=None):
    """The face the Isometric view puts on the left: the defined mouth (the largest), else the largest driver whose
    front is the outside, else the largest port exit. (outward unit normal, centre m), or None. A mouth that does
    not separate the air yet (the
    box still open elsewhere) faces away from the model's centre `centre` (m)."""
    if build is None:
        return None
    S = build.surfaces

    def outward(s):
        n = np.asarray(s["normal"], float)
        if s.get("plus") != s.get("minus") and "Exterior" in (s.get("plus"), s.get("minus")):
            return n * (1 if s.get("plus") == "Exterior" else -1)
        if centre is None:
            return None
        return n if float(n @ (np.asarray(s["centre"], float) - np.asarray(centre, float))) >= 0 else -n
    mouths = [s for s in S.values() if s.get("role") == "mouth" and outward(s) is not None]
    if mouths:
        s = max(mouths, key=lambda s: s.get("area", 0.0))
        n = outward(s)
    else:
        out = [nm for nm, d in build.drivers.items() if d.get("front") == "Exterior" and not d.get("passive")
               and nm in S]
        if not out:                                   # the drivers face inside (a bandpass): the largest port exit,
            ends = [s for s in S.values() if s.get("role") == "port end"   # so the Iso shows the outside opening
                    and "Exterior" in (s.get("plus"), s.get("minus")) and outward(s) is not None]   # (BANDPASS3)
            if not ends:
                return None
            s = max(ends, key=lambda s: s.get("area", 0.0))
            n = outward(s)
            ln = float(np.linalg.norm(n))
            return (n / ln, np.asarray(s["centre"], float)) if ln > 1e-12 else None
        nm = max(out, key=lambda nm: S[nm].get("area", 0.0))
        s, el = S[nm], definition.get(nm) if definition is not None else None
        sign = 1 if s.get("method") == "faces" or el is None else el.params.get("front_sign", 1)
        n = np.asarray(s["normal"], float) * sign
    ln = float(np.linalg.norm(n))
    return (n / ln, np.asarray(s["centre"], float)) if ln > 1e-12 else None


MODES = ("shaded_edges", "shaded", "wireframe")
MODE_TEXT = {"shaded_edges": "Shaded + edges", "shaded": "Shaded", "wireframe": "Wireframe"}


def _placed(src, centre, axis, scale, src_axis):
    """The output of a VTK source turned from its own axis onto `axis`, scaled and moved to `centre` (mm)."""
    t = vtkTransform()
    t.Translate(*centre)
    rot = np.cross(src_axis, axis)
    ang = np.degrees(np.arccos(np.clip(src_axis @ axis, -1, 1)))
    if np.linalg.norm(rot) > 1e-9:
        t.RotateWXYZ(ang, *rot)
    elif ang > 90:
        t.RotateWXYZ(180, *(np.roll(src_axis, 1)))
    t.Scale(*scale)
    tf = vtkTransformFilter()
    tf.SetTransform(t)
    tf.SetInputConnection(src.GetOutputPort())
    tf.Update()
    return tf.GetOutput()


def _in_polygon(poly, q) -> np.ndarray:
    """Even-odd test: which of the 2D points q (N x 2) lie inside the polygon (M x 2), concave or not."""
    q = np.atleast_2d(q)
    x, y = q[:, :1], q[:, 1:]
    a, b = poly, np.roll(poly, -1, axis=0)
    cond = (a[:, 1] > y) != (b[:, 1] > y)
    xi = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(b[:, 1] == a[:, 1], 1e-30, b[:, 1] - a[:, 1])
    return (np.sum(cond & (x < xi), axis=1) % 2) == 1


def _fill_polygon(poly, holes=()):
    """Triangles filling a 2D polygon (concave too) less the holes (e.g. the coplanar faces that close part of an
    opening): a Delaunay mesh of the densified edges, kept where the triangle's centre is in the open part."""
    from scipy.spatial import Delaunay
    loops = [np.asarray(poly, float)] + [np.asarray(h, float) for h in holes]
    size = float(np.ptp(loops[0], axis=0).max()) or 1.0
    step = size / 40
    pts = []
    for lp in loops:
        for a, b in zip(lp, np.roll(lp, -1, axis=0)):
            k = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
            pts.append(a + (b - a) * np.arange(k)[:, None] / k)
    pts = np.unique(np.round(np.vstack(pts), 6), axis=0)
    try:
        tri = Delaunay(pts).simplices
    except Exception:                                          # degenerate (all on a line)
        return pts, np.zeros((0, 3), int)
    m = pts[tri].mean(axis=1)
    keep = _in_polygon(loops[0], m)
    for h in loops[1:]:
        keep &= ~_in_polygon(h, m)
    return pts, tri[keep]


def _in_fill(fill3, tris, p, u, w) -> bool:
    """Is the point p (in the fill's plane) on one of its triangles?"""
    if not len(tris):
        return False
    P = np.c_[fill3 @ u, fill3 @ w]
    q = np.array([p @ u, p @ w])
    A, B, C = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    d = (B[:, 1] - C[:, 1]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 1] - C[:, 1])
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    l1 = ((B[:, 1] - C[:, 1]) * (q[0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (q[1] - C[:, 1])) / d
    l2 = ((C[:, 1] - A[:, 1]) * (q[0] - C[:, 0]) + (A[:, 0] - C[:, 0]) * (q[1] - C[:, 1])) / d
    return bool(np.any((l1 >= -1e-6) & (l2 >= -1e-6) & (l1 + l2 <= 1 + 1e-6)))


def _polydata(points, tris=None, lines=None):
    pd = vtkPolyData()
    p = vtkPoints()
    p.SetData(numpy_to_vtk(np.ascontiguousarray(points, float), deep=True))
    pd.SetPoints(p)
    if tris is not None and len(tris):
        cells = np.hstack([np.full((len(tris), 1), 3), tris]).astype(np.int64).ravel()
        ca = vtkCellArray()
        ca.ImportLegacyFormat(numpy_to_vtkIdTypeArray(cells, deep=True))
        pd.SetPolys(ca)
    if lines is not None:
        ca = vtkCellArray()
        for ln in lines:
            ca.InsertNextCell(len(ln))
            for i in ln:
                ca.InsertCellPoint(int(i))
        pd.SetLines(ca)
    return pd


def _closest_on_polyline(P, q):
    """Point of the polyline P (n, 3) closest to q: on a segment, not snapped to a vertex. Straight
    B-rep edges have only their two corners as points, and a corner is shared by several edges."""
    if len(P) < 2:
        return P[0] if len(P) else q
    a, b = P[:-1], P[1:]
    ab = b - a
    t = np.clip(((q - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-18), 0.0, 1.0)
    c = a + t[:, None] * ab
    return c[int(np.argmin(np.linalg.norm(c - q, axis=1)))]


# The 3D view's mouse, File > Settings > Controls (the user, 22.11 and 8.12: as in SolidWorks, middle drag orbits).
# orbit / pan: the button that drags it ("left", "middle", "right"; pan also "shift_left"); Ctrl + middle drag always
# pans (SolidWorks). zoom_step: % per wheel notch, 0 Auto (15 %).
CONTROLS = dict(orbit="middle", pan="shift_left", orbit_invert_y=False, zoom_invert=False, zoom_step=0.0,
                zoom_to_pointer=True)
ZOOM_STEP_AUTO = 15.0


class _ClickStyle(vtkInteractorStyleTrackballCamera):
    """The view's mouse: orbit and pan on the buttons of `controls` (Settings > Controls), the wheel through on_wheel,
    a left click that did not drag picks (on_click), a right click that did not drag opens the view's menu."""

    def __init__(self, on_click, on_move=None, drag=None, on_right=None, on_wheel=None, controls=None):
        super().__init__()
        self._on_wheel = on_wheel                         # zoom about the mouse point (CAD), not the view centre
        self._on_click, self._on_move, self._down = on_click, on_move, None
        self._drag, self._dragging = drag, False          # drag: (start(x, y) -> bool, move(x, y), end())
        self._on_right, self._rdown = on_right, None      # a right click that did not drag: the view's menu
        self.controls = dict(CONTROLS, **(controls or {}))
        self.renderer = None                              # the model's renderer (not the axes' corner)
        self._nav = None                                  # (action "orbit" / "pan", its button) while one drags
        for b in ("Left", "Middle", "Right"):
            self.AddObserver(f"{b}ButtonPressEvent", lambda o, e, b=b.lower(): self._press(b))
            self.AddObserver(f"{b}ButtonReleaseEvent", lambda o, e, b=b.lower(): self._release(b))
        self.AddObserver("MouseMoveEvent", self._move)
        self.AddObserver("MouseWheelForwardEvent", lambda o, e: self._wheel(True))
        self.AddObserver("MouseWheelBackwardEvent", lambda o, e: self._wheel(False))

    def action(self, button, shift=False, ctrl=False):
        """What a drag of `button` does with these keys held: "orbit", "pan" or None."""
        c = self.controls
        if button == "left" and shift and c["pan"] == "shift_left":
            return "pan"
        if button == "middle" and ctrl:                   # SolidWorks
            return "pan"
        if button == c["orbit"]:
            return "orbit"
        if button == c["pan"]:
            return "pan"
        return None

    def _wheel(self, forward):
        if self._on_wheel is None:
            (self.OnMouseWheelForward if forward else self.OnMouseWheelBackward)()
            return
        self._on_wheel(*self.GetInteractor().GetEventPosition(), forward)

    def _start(self, button):
        it = self.GetInteractor()
        act = self.action(button, bool(it.GetShiftKey()), bool(it.GetControlKey()))
        if act is None or self._nav is not None:
            return
        if self.renderer is not None:
            self.SetCurrentRenderer(self.renderer)
        else:
            self.FindPokedRenderer(*it.GetEventPosition())
        if self.GetCurrentRenderer() is None:
            return
        self._nav = (act, button)
        (self.StartRotate if act == "orbit" else self.StartPan)()

    def _stop(self, button, render=True):
        if self._nav is None or self._nav[1] != button:
            return
        act, self._nav = self._nav[0], None
        it = self.GetInteractor()
        if not render:                                   # a click, not a turn: the click's own update renders, not
            it.EnableRenderOff()                         # the end of a rotation as well (one render less per pick)
        try:
            (self.EndRotate if act == "orbit" else self.EndPan)()
        finally:
            it.EnableRenderOn()

    def _orbit(self):
        """vtkInteractorStyleTrackballCamera.Rotate, with the vertical direction inverted on request."""
        it, ren = self.GetInteractor(), self.GetCurrentRenderer()
        (x, y), (lx, ly) = it.GetEventPosition(), it.GetLastEventPosition()
        w, h = ren.GetRenderWindow().GetSize()
        k = -20.0 * self.GetMotionFactor()
        dy = (ly - y) if self.controls.get("orbit_invert_y") else (y - ly)
        cam = ren.GetActiveCamera()
        cam.Azimuth((x - lx) * k / max(w, 1))
        cam.Elevation(dy * k / max(h, 1))
        cam.OrthogonalizeViewUp()
        if self.GetAutoAdjustCameraClippingRange():
            ren.ResetCameraClippingRange()
        if it.GetLightFollowCamera():
            ren.UpdateLightsGeometryToFollowCamera()
        self.InvokeEvent("InteractionEvent")
        it.Render()

    def _move(self, obj, ev):
        if self._dragging:                               # dragging a handle: no rotation
            self._drag[1](*self.GetInteractor().GetEventPosition())
            return
        if self._nav is not None and self._nav[0] == "orbit":
            self._orbit()
        else:
            self.OnMouseMove()                           # a pan (VTK's), or nothing
        if self._on_move:
            self._on_move(*self.GetInteractor().GetEventPosition())

    def _press(self, button):
        pos = self.GetInteractor().GetEventPosition()
        if button == "left":
            self._down = pos
            if self._drag and self._drag[0](*pos):
                self._dragging = True
                return
        elif button == "right":
            self._rdown = pos
        self._start(button)

    @staticmethod
    def _still(a, b):
        return bool(a and abs(b[0] - a[0]) + abs(b[1] - a[1]) <= 3)

    def _release(self, button):
        up = self.GetInteractor().GetEventPosition()
        if button == "left":
            if self._dragging:
                self._dragging, self._down = False, None
                self._drag[2]()
                return
            click = self._still(self._down, up)
            self._stop("left", render=not click)
            self._down = None
            if click:
                self._on_click(*up)
        elif button == "right":
            click = self._still(self._rdown, up)
            self._stop("right", render=not click)
            self._rdown = None
            if click and self._on_right:
                self._on_right(*up)
        else:
            self._stop(button)


class ModelView(QWidget):
    facePicked = Signal(int)          # face tag, or -1 for empty space
    stateChanged = Signal()           # display mode / section / view changed
    sectionChanged = Signal()         # the section plane moved (dialogs follow it)
    cursorMoved = Signal(object)      # model point under the mouse (mm) or None
    upChosen = Signal(int)            # the user picked an up axis (0, 1, 2)
    hoverInfo = Signal(str)           # what the cursor is over in a pick mode (status bar)
    pathsToggled = Signal(bool)       # the Paths button: show / hide the air paths (Check paths)
    modeChosen = Signal(str)          # the user chose a display mode (HUD button, View menu, keys 1 / 2 / 3)
    userSectionChanged = Signal(str)  # the user's section: "ok" / "cancel" (section tool), "off" (section removed)
    fieldRequested = Signal(str)      # its drop-down: "" lines, "pressure", "velocity" along the paths (block D)
    methodKey = Signal(int)           # keys 1 / 2 in a pick mode: Detected / Geometry
    tabPressed = Signal()             # Tab in the "opening" pick mode: the next opening of the list
    escapePressed = Signal()          # Esc in the view: the open tool clears its selection, then closes
    deletePressed = Signal()          # Delete in the view: a picked-up probe label's probe deleted
    emptyClicked = Signal()           # a plain click on empty space in a pick mode: the tool clears its selection
    hiddenChanged = Signal()          # faces hidden / shown (Alt+click, Show all, Isolate)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.doc = None
        self.pick_mode, self.pick_callback = "face", None
        self.geo_edges, self.geo_faces = True, True       # "auto" pick mode: what a click can take (the toggles)
        self.geo_curved = False                           # "auto": curved faces count too (a port's tube wall)
        self.plane_arrow = False                          # a picker's plane: the drag arrow without the section bar
        self.openings = []                                # "opening" pick mode: [dict(index, used, hull...)]
        self.overlay_actors, self.overlay_bore, self.path_discs, self.path_tubes = [], [], [], []
        self.path_actors, self.paths_on = [], False
        self.mode = "shaded_edges"
        self.up_axis, self.up_sign = 1, 1                 # the up axis and its sign (-1: a floor on the + side)
        self.section = dict(enabled=False, axis=2, value=0.0, origin=None, normal=None, flip=False)   # axis 3: face plane
        self._sec_last = None                             # the user's last section, turned off (open_section_tool)
        self.pieces = []
        self._hover_pos, self._hover_key = None, None
        self._cycle, self._candidates, self._seg, self.label_actors, self._auto_list = 0, [], None, [], []
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(25)                 # coalesce mouse moves (software rendering is slow)
        self._hover_timer.timeout.connect(self._hover)
        self.selected: list[int] = []
        self.hidden: set[int] = set()                     # faces hidden by Alt+click or Isolate (not drawn, not picked)
        self.isolated = None                              # (space name, hidden faces before) while a space is isolated
        self.edge_faces, self.edge_hidden = {}, np.zeros(0, bool)
        self._alt_click = False
        self.face_filter, self.face_info = None, None     # face picks limited to these faces (seen through others)
        g = QGridLayout(self)
        g.setContentsMargins(0, 0, 0, 0)
        self.vtk = QVTKRenderWindowInteractor(self)
        g.addWidget(self.vtk, 0, 0)
        self.iso_face = None                              # (outward normal, centre m): Iso puts it on the left
        self.hud = self._hud()
        g.addWidget(self.hud, 0, 0, Qt.AlignTop | Qt.AlignHCenter)
        self.tag = QLabel("No model")
        self.tag.setObjectName("viewTag")
        g.addWidget(self.tag, 0, 0, Qt.AlignBottom | Qt.AlignLeft)
        self.overlays.append(self.tag)

        self.ren = vtkRenderer()
        self.path_scale = 1.0
        self.field_hook = None                            # the pressure / velocity colouring (app.field_view)
        self.paths_shown, self.paths_stale = None, False  # the Paths drawn as lines, and whether out of date
        self.stale_hook = None                            # the window: paths -> True when drawn for another definition
        self.export_hook = None                           # (painter, W, H) -> bool: its key into a saved image
        self.bg_choice = "gradient"
        self.set_background(render=False)
        theme.on_change(self._follow_theme)
        self.ren.GetActiveCamera().SetParallelProjection(True)   # CAD default: no perspective (P8)
        self._lights()
        rw = self.vtk.GetRenderWindow()
        rw.AddRenderer(self.ren)
        rw.SetNumberOfLayers(2)                           # layer 1: labels drawn on top of the model
        self.ren_top = vtkRenderer()
        self.ren_top.SetLayer(1)
        self.ren_top.InteractiveOff()
        self.ren_top.SetActiveCamera(self.ren.GetActiveCamera())
        rw.AddRenderer(self.ren_top)
        rw.SetMultiSamples(4)
        self.iren = rw.GetInteractor()
        self.style = _ClickStyle(self._clicked, self._moved,   # keep a Python reference, or its state is lost
                                 drag=(self._arrow_press, self._arrow_drag, self._arrow_release),
                                 on_right=self._right_click, on_wheel=self._wheel_zoom)
        self.style.renderer = self.ren
        self.iren.SetInteractorStyle(self.style)
        self.vtk.installEventFilter(self)                  # Tab cycles through the edges under the cursor
        self.picker = vtkCellPicker()
        self.picker.SetTolerance(0.0005)
        self.list_picker = vtkCellPicker()                # one actor at a time (faces, section pieces)
        self.list_picker.SetTolerance(0.0005)
        self.list_picker.PickFromListOn()
        self.plane = vtkPlane()
        self.plane_tol = vtkPlane()                       # 1 mm past the section: overlays on the cut stay drawn
        self._arrow_hot = False                           # the drag arrow under the mouse or dragged: orange
        axes = vtkAxesActor()
        axes.SetShaftTypeToCylinder()
        self.axes = vtkOrientationMarkerWidget()
        self.axes.SetOrientationMarker(axes)
        self.axes.SetInteractor(self.iren)
        self.axes.SetViewport(0.0, 0.0, 0.14, 0.2)
        self.ren.AddObserver("StartEvent", self._clip_range)
        self.vtk.Initialize()
        self.axes.SetEnabled(1)
        self.axes.InteractiveOff()
        self.actors = {}

    # ---- HUD -----------------------------------------------------------------------------
    def _hud(self):
        # one panel for both rows: an unpainted area of an overlay shows black over the OpenGL view
        box = QFrame()
        box.setObjectName("hud")
        v = QGridLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        bar = QFrame()
        bar.setObjectName("hudrow")
        h = QHBoxLayout(bar)
        h.setContentsMargins(6, 3, 6, 3)
        h.setSpacing(2)
        h.addStretch(1)
        self.buttons = {}

        self.hud_desc = {k: d for k, (_n, d) in HUD_TIPS.items()}   # (set_up() names the Top axis in "normal")
        self.button_actions = {}                         # the window's actions: their keys in the tips

        def btn(key, icon, cb, checkable=False):
            b = QToolButton()
            theme.set_icon(b, icon)
            b.setIconSize(QSize(17, 17))
            b.setCheckable(checkable)
            b.clicked.connect(cb)
            h.addWidget(b)
            self.buttons[key] = b
            return b

        btn("fit", "fit-to-screen", lambda: self.fit())
        iso = btn("iso", "rotate-3d", lambda: self.set_view("iso"))
        from PySide6.QtGui import QAction
        from PySide6.QtWidgets import QMenu
        self.view_menu = QMenu(iso)                      # the standard views (the window's actions with their keys
        self.view_menu.setToolTipsVisible(True)          # replace these: set_view_actions); tooltip: the axis
        acts = {}
        for nm in VIEW_ORDER:
            acts[nm] = QAction(VIEW_TEXT[nm], self.view_menu)
            acts[nm].triggered.connect(lambda _=False, nm=nm: self.set_view(nm))
        self.set_view_actions(acts)
        iso.setMenu(self.view_menu)
        iso.setPopupMode(QToolButton.MenuButtonPopup)
        iso.setStyleSheet("QToolButton { padding-right: 16px; } "            # the arrow its own room (it clipped, V8)
                          "QToolButton::menu-button { width: 14px; border-left: 1px solid palette(mid); }")
        btn("normal", "arrow-collapse-down", lambda: self.normal_to())
        btn("persp", "perspective-more", lambda c: self.set_perspective(c), checkable=True)
        self.up_box = QComboBox()
        self.up_box.addItems(["X up", "Y up", "Z up"])
        self.up_box.setCurrentIndex(1)
        self.up_box.setToolTip("Up axis of the model: standard views, Floor default, polar planes")
        self.up_box.activated.connect(lambda i: self.upChosen.emit(i))
        h.addWidget(self.up_box)
        self.up_box.setVisible(False)                    # the up axis is the model's, set by the Environment's bottom
                                                         # (audit D7); kept for projects and scripts
        h.addSpacing(6)
        for m, ic in (("shaded_edges", "cube"), ("shaded", "cube-outline"), ("wireframe", "cube-unfolded")):
            btn(m, ic, lambda _=False, m=m: self._mode_clicked(m), checkable=True)
        self.buttons[self.mode].setChecked(True)
        h.addSpacing(6)
        btn("section", "box-cutter", lambda c: self.open_section_tool() if c else self.section_off(),
            checkable=True)
        btn("origin", "axis-arrow", lambda c: self.show_origin(c), checkable=True)
        pb = btn("paths", "vector-polyline", lambda c: self.pathsToggled.emit(c), checkable=True)
        pmenu = QMenu(pb)
        from PySide6.QtGui import QActionGroup
        self.field_actions = {}
        grp = QActionGroup(pmenu)
        for key, text in (("", "Lines"), ("pressure", "Pressure"), ("velocity", "Velocity")):
            a = pmenu.addAction(text)
            a.setCheckable(True)
            a.setChecked(key == "")
            grp.addAction(a)
            a.triggered.connect(lambda _=False, key=key: self.fieldRequested.emit(key))
            self.field_actions[key] = a
        pb.setMenu(pmenu)
        pb.setPopupMode(QToolButton.MenuButtonPopup)
        pb.setStyleSheet("QToolButton { padding-right: 16px; } "
                         "QToolButton::menu-button { width: 14px; border-left: 1px solid palette(mid); }")
        self.buttons["origin"].setChecked(True)
        btn("hidden", "eye-off-outline", lambda: self.show_all_faces())
        self.buttons["hidden"].setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.buttons["hidden"].setVisible(False)
        self._hud_tips()
        h.addStretch(1)
        v.addWidget(bar, 0, 0)

        # the section tool (SolidWorks-like): plane from a face or a standard plane, offset, flip; OK keeps the
        # section and closes the panel, Cancel goes back to how it was
        self.secbar = QFrame()
        self.secbar.setObjectName("hudrow")
        s = QHBoxLayout(self.secbar)
        s.setContentsMargins(8, 3, 8, 3)
        s.addWidget(QLabel("<b>Section</b>"))
        self.sec_btns = {}
        for key, ic, tip in (("face", "cursor-default-click-outline", "Click a flat face. The section snaps to its plane."),
                             ("front", "cube-scan", "Front plane: normal along the front axis"),
                             ("top", "arrow-collapse-down", "Top plane: normal along the up axis"),
                             ("right", "arrow-collapse-left", "Right plane: normal along the right axis")):
            b = QToolButton()
            b.setText(key.capitalize())
            theme.set_icon(b, ic)
            b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, k=key: self._sec_plane_button(k))
            s.addWidget(b)
            self.sec_btns[key] = b
        self.sec_axis = QComboBox()                       # the plane as stored (X / Y / Z / Face); kept for state
        self.sec_axis.addItems(["X", "Y", "Z", "Face"])
        self.sec_axis.setCurrentIndex(2)
        self.sec_axis.model().item(3).setEnabled(False)
        self.sec_axis.currentIndexChanged.connect(lambda i: self.set_section(axis=i))
        self.sec_axis.setVisible(False)
        s.addWidget(self.sec_axis)
        self.sec_slider = QSlider(Qt.Horizontal)
        self.sec_slider.setRange(0, 1000)
        self.sec_slider.setFixedWidth(180)
        self.sec_slider.valueChanged.connect(self._slider)
        s.addWidget(self.sec_slider)
        self.sec_value = QDoubleSpinBox()
        self.sec_value.setDecimals(1)
        self.sec_value.setSuffix(" mm")
        self.sec_value.setRange(-1e6, 1e6)
        self.sec_value.setKeyboardTracking(False)
        self.sec_value.setToolTip("Plane position. For a face plane, the offset along its normal")
        self.sec_value.valueChanged.connect(lambda val: self.set_section(value=val))
        s.addWidget(self.sec_value)
        for key, ic, tip, fn in (("flip", "swap-vertical", "Flip: show the other side of the cut", self.flip_section),
                                 ("ok", "check", "OK (Enter): keep the section", self.section_ok),
                                 ("cancel", "close", "Cancel (Esc): back to the section as it was",
                                  self.section_cancel)):
            b = QToolButton()
            theme.set_icon(b, ic)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, fn=fn: fn())
            s.addWidget(b)
            self.sec_btns[key] = b
        self.secbar.setVisible(False)
        v.addWidget(self.secbar, 1, 0)
        from PySide6.QtWidgets import QAbstractSpinBox
        for sp in self.secbar.findChildren(QAbstractSpinBox):   # Enter in the bar's fields: the tick (VM5)
            sp.installEventFilter(self)
        self.overlays = [bar, self.secbar]
        return box

    def _axis_range(self, axis):
        b = self.doc.bbox * 1e3
        if axis == 3:                                     # offsets along the face normal that cross the model
            corners = np.array([[b[i], b[j], b[k]] for i in (0, 3) for j in (1, 4) for k in (2, 5)])
            d = (corners - np.asarray(self.section["origin"])) @ np.asarray(self.section["normal"])
            return float(d.min()), float(d.max())
        return b[axis], b[axis + 3]

    def _slider(self, i):
        if self.doc is None:
            return
        lo, hi = self._axis_range(self.section["axis"])
        self.set_section(value=lo + (hi - lo) * i / 1000.0)

    # ---- model ---------------------------------------------------------------------------
    def set_document(self, doc):
        self.ren.RemoveAllViewProps()
        self.ren_top.RemoveAllViewProps()
        self._hover_top = None
        self.doc, self.selected, self.actors, self.overlay_actors, self.overlay_clip = doc, [], {}, [], []
        self.path_actors, self.paths_on, self.overlay_bore, self.path_discs, self.overlay_dim = [], False, [], [], []
        self.paths_shown, self.paths_stale = None, False
        self._field_parts = None                          # (the field drawn last: its actors and arrays let go)
        self.buttons["paths"].setChecked(False)
        self.label_actors, self._candidates, self._cycle, self._auto_list, self.openings = [], [], 0, [], []
        self.hidden, self.isolated = set(), None
        self.iso_face = None                              # the next build's mouth / driver (set_overlays)
        self._sec_last = None                             # another model: the section tool starts on the front plane
        self._centred_lines, self.drawn_shift = {}, []    # the path lines centred in this model's passages
        self.air_boxes, self.air_faces, self._walls_air = [], frozenset(), None   # (set_air_plates)
        self._air_walls = None                            # (set_air_walls)
        self._update_hidden_button()
        if doc is None:
            self._set_tag("No model")
            self.render()
            return
        d = doc.display
        P = d["points"] * 1e3
        surf = _polydata(P, d["triangles"])
        fa = numpy_to_vtk(d["face"].astype(np.int32), deep=True)
        fa.SetName("face")
        surf.GetCellData().AddArray(fa)
        nrm = vtkPolyDataNormals()
        nrm.SetInputData(surf)
        nrm.SetFeatureAngle(35)
        nrm.SplittingOn()
        nrm.Update()
        self.surface = nrm.GetOutput()
        clean = vtkCleanPolyData()                       # merged copy for closed-surface cutting
        clean.SetInputData(surf)
        clean.Update()
        self.closed = clean.GetOutput()
        self._walls = None                               # its cell locator, built on the first closed-end square
        pts, lines, n = [], [], 0
        for _, poly in d["edges"]:
            pts.append(poly * 1e3)
            lines.append(range(n, n + len(poly)))
            n += len(poly)
        self.edges = _polydata(np.vstack(pts), lines=lines)     # cell i = B-rep edge i
        self.edge_polys = [poly * 1e3 for _, poly in d["edges"]]
        self.edge_tags = [int(t) for t, _ in d["edges"]]
        a, b, e = [], [], []                                     # segments of every edge, for screen-space picking
        for i, poly in enumerate(self.edge_polys):
            if len(poly) >= 2:
                a.append(poly[:-1])
                b.append(poly[1:])
                e.append(np.full(len(poly) - 1, i))
        self._seg = (np.vstack(a), np.vstack(b), np.concatenate(e)) if a else None
        T = d["triangles"]                                       # triangles for ray casting (faces under the cursor)
        self._tri = (P[T[:, 0]], P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]], np.asarray(d["face"]))
        size = np.linalg.norm(doc.bbox[3:] - doc.bbox[:3]) * 1e3
        self.edge_closed = np.array([len(p_) > 2 and np.linalg.norm(p_[0] - p_[-1]) < 1e-6 * max(size, 1) for p_ in self.edge_polys])
        self.edge_faces = {}                                     # edge index -> the faces it bounds
        pos = {t: i for i, t in enumerate(self.edge_tags)}
        for f, es in d.get("face_edges", {}).items():
            for e in es:
                if e in pos:
                    self.edge_faces.setdefault(pos[e], set()).add(int(f))
        self.edge_solid = np.array([bool(self.edge_closed[i]) and self._loop_holds_face(i)
                                    for i in range(len(self.edge_polys))], bool)
        self.edge_hidden = np.zeros(len(self.edge_polys), bool)

        self.actors["solid"] = self._actor(self.surface, theme.SOLID, pickable=True)
        self.actors["solid"].GetProperty().SetSpecular(0.15)
        self.actors["solid"].GetProperty().SetAmbient(self.SOLID_AMBIENT)   # B-247 (_lights)
        sm = self.actors["solid"].GetMapper()                 # push faces back so B-rep edges stay visible
        sm.SetResolveCoincidentTopologyToPolygonOffset()
        sm.SetRelativeCoincidentTopologyPolygonOffsetParameters(1.5, 1.5)
        self.actors["edges"] = self._actor(self.edges, theme.EDGES, width=1.8)
        self.actors["cap"] = self._actor(vtkPolyData(), theme.SECTION_CAP)
        self.actors["highlight"] = self._actor(vtkPolyData(), theme.HIGHLIGHT)
        self.actors["highlight"].GetMapper().SetResolveCoincidentTopologyToPolygonOffset()
        # the solid's own slope offset and 3 depth units in front, its triangles on the solid's own points
        # (select_faces): the depth of its face, so it shows on that face and hides behind a face in front of it, as
        # SolidWorks draws a selection on the far side. The old -2 / -2 came 3.5 times the depth slope forward,
        # through a 0.2 mm cone seen at an angle (B-171)
        self.actors["highlight"].GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(1.5, -1.5)
        self.actors["pieces"] = self._actor(vtkPolyData(), (0.95, 0.75, 0.25))
        self.actors["pieces"].GetProperty().SetOpacity(0.45)
        self.actors["piece_lines"] = self._actor(vtkPolyData(), (1.0, 0.85, 0.35), width=2.0)
        self.actors["chosen"] = self._actor(vtkPolyData(), (0.2, 0.85, 0.35))
        self.actors["hover"] = self._actor(vtkPolyData(), theme.PREHIGHLIGHT, width=5.0)
        for k in ("pieces", "chosen", "hover"):
            mp = self.actors[k].GetMapper()
            mp.SetResolveCoincidentTopologyToPolygonOffset()
            mp.SetRelativeCoincidentTopologyPolygonOffsetParameters(-4, -4)
        self.actors["origin"] = self._origin_actor(np.linalg.norm(doc.size) * 1e3)
        for i, a in enumerate(self._origin_labels(np.linalg.norm(doc.size) * 1e3)):
            self.actors[f"origin_{'xyz'[i]}"] = a
        for a in self.actors.values():
            self.ren.AddActor(a)
        self._hover_top = self._actor(vtkPolyData(), theme.PREHIGHLIGHT, width=4.0)   # the hovered edge again, over
        self._hover_top.SetPickable(False)                  # every fill (layer 1): it shows through see-through
        self.ren_top.AddActor(self._hover_top)              # surfaces and previews (L3)
        self.show_origin(self.buttons["origin"].isChecked(), render=False)
        self.pieces = []
        b = doc.bbox * 1e3
        self.section.update(origin=None, normal=None, axis=min(self.section["axis"], 2))
        self.sec_axis.model().item(3).setEnabled(False)
        self.section["value"] = float((b[self.section["axis"]] + b[self.section["axis"] + 3]) / 2)
        self.set_mode(self.mode, render=False)
        self._apply_section()
        self.set_view("iso")

    def _actor(self, pd, color, width=None, pickable=False):
        m = vtkPolyDataMapper()
        m.SetInputData(pd)
        m.ScalarVisibilityOff()
        a = vtkActor()
        a.SetMapper(m)
        a.GetProperty().SetColor(*color)
        if width:
            a.GetProperty().SetLineWidth(width)
        a.SetPickable(pickable)
        return a

    BACKGROUNDS = {"gradient": "Gradient", "dark": "Plain dark", "light": "Plain light", "white": "White"}

    def _follow_theme(self):
        from shiboken6 import isValid
        if not isValid(self) or not self.isVisible():    # a closed window: nothing to draw (a render here crashes)
            return
        self.refresh_colours()

    def refresh_colours(self):
        """The theme's colours (and Settings > Colours) on the model, its edges, the section cap, the highlights and
        the background."""
        for key, c in (("solid", theme.SOLID), ("edges", theme.EDGES), ("cap", theme.SECTION_CAP),
                       ("highlight", theme.HIGHLIGHT), ("hover", theme.PREHIGHLIGHT)):
            a = self.actors.get(key)
            if a is not None and hasattr(a, "GetProperty"):
                a.GetProperty().SetColor(*c)
        if getattr(self, "_hover_top", None) is not None:
            self._hover_top.GetProperty().SetColor(*theme.PREHIGHLIGHT)
        self.set_background()

    def set_background(self, choice: str | None = None, render: bool = True):
        """The 3D view's background: the theme's gradient, plain dark, plain light, or white (for screenshots)."""
        if choice:
            self.bg_choice = choice
        c = self.bg_choice
        if c == "gradient":
            self.ren.GradientBackgroundOn()
            self.ren.SetBackground(*theme.VIEW_BG_BOTTOM)
            self.ren.SetBackground2(*theme.VIEW_BG_TOP)
        else:
            self.ren.GradientBackgroundOff()
            self.ren.SetBackground(*{"dark": (0.16, 0.17, 0.19), "light": (0.86, 0.87, 0.89), "white": (1.0, 1.0, 1.0)}
                                   .get(c, (0.16, 0.17, 0.19)))
        if render:
            self.render()

    @staticmethod
    def _origin_actor(size_mm):
        ax = vtkAxesActor()
        ax.SetTotalLength(*([size_mm * 0.06] * 3))      # small; X red, Y green, Z blue (VM 02.11.26)
        ax.SetShaftTypeToLine()
        for col, props in (((0.90, 0.25, 0.25), (ax.GetXAxisShaftProperty(), ax.GetXAxisTipProperty())),
                           ((0.30, 0.80, 0.30), (ax.GetYAxisShaftProperty(), ax.GetYAxisTipProperty())),
                           ((0.30, 0.50, 1.00), (ax.GetZAxisShaftProperty(), ax.GetZAxisTipProperty()))):
            for prop in props:
                prop.SetColor(*col)
        ax.SetConeRadius(0.25)
        ax.SetAxisLabels(False)              # 2D captions are drawn on top of the model; see _origin_labels
        ax.SetPickable(False)
        ax.SetUseBounds(False)
        return ax

    def _origin_labels(self, size_mm):
        """X / Y / Z as 3D text at the axis tips, facing the camera and hidden behind the model like the axes."""
        out = []
        tip = size_mm * 0.12 * 1.12
        for i, (txt, col) in enumerate((("X", (1, 0.3, 0.3)), ("Y", (0.4, 1, 0.4)), ("Z", (0.45, 0.6, 1)))):
            vt = vtkVectorText()
            vt.SetText(txt)
            m = vtkPolyDataMapper()
            m.SetInputConnection(vt.GetOutputPort())
            f = vtkFollower()
            f.SetMapper(m)
            f.SetScale(*([size_mm * 0.022] * 3))
            pos = [0.0, 0.0, 0.0]
            pos[i] = tip
            f.SetPosition(*pos)
            f.SetCamera(self.ren.GetActiveCamera())
            f.GetProperty().SetColor(*col)
            f.SetPickable(False)
            f.SetUseBounds(False)
            out.append(f)
        return out

    def show_origin(self, on=True, render=True):
        self.buttons["origin"].setChecked(bool(on))
        for k in ("origin", "origin_x", "origin_y", "origin_z"):
            a = self.actors.get(k)
            if a is not None:
                a.SetVisibility(bool(on) and k == "origin")   # no X / Y / Z on the model (C5)
        if render and self.actors.get("origin") is not None:
            self.render()

    MAX_DEPTH_RATIO = 200.0      # far / near: keeps a 24-bit depth buffer at ~0.02 mm on cabinet-sized models

    def _clip_range(self, *_):
        """Near and far planes from the model and its overlays, not from the floor grid: a floor reaching
        under the camera pulled the near plane to a few mm, and the depth buffer (24 bit, software
        rendering) then showed internal edges through 18 mm panels. The range is widened so the grid
        stays visible around the model. Zoomed in, the camera is inside the model's box and VTK lets the near
        plane fall to far/10000; it is kept at far/200 at least (closer than that is clipped)."""
        if self.doc is None:
            return
        self.ren.ResetCameraClippingRange(*self.ren.ComputeVisiblePropBounds())
        cam = self.ren.GetActiveCamera()
        near, far = cam.GetClippingRange()
        far *= 2.0
        cam.SetClippingRange(max(near * 0.3, far / self.MAX_DEPTH_RATIO), far)

    # ---- display -------------------------------------------------------------------------
    def _mode_clicked(self, mode):
        """A display-mode button: the mode the user chose; the paths stay on (P6: shaded, the cabinet is solid and the
        paths show through its openings and in a section)."""
        self.choose_mode(mode)

    def choose_mode(self, mode):
        """The user's display mode (HUD button, View menu, keys): set, and told to the window (modeChosen), which keeps
        it for the paths view while the paths show."""
        self.set_mode(mode)
        self.modeChosen.emit(mode)

    def set_mode(self, mode, render=True):
        self.mode = mode
        for m in MODES:
            self.buttons[m].setChecked(m == mode)
        if self.doc is not None:
            solid = self.actors["solid"].GetProperty()
            if mode == "wireframe":
                solid.SetOpacity(0.08)
                self.actors["edges"].GetProperty().SetColor(0.83, 0.85, 0.87)
            else:
                solid.SetOpacity(1.0)                    # solid with the paths too: they show through the openings
                self.actors["edges"].GetProperty().SetColor(*theme.EDGES)   # and in a section (P6)
            self.actors["edges"].SetVisibility(mode != "shaded")
            self.actors["highlight"].GetProperty().SetOpacity(   # the user, 7.12 (image4): the selected face see-through
                self.WIRE_SELECTED if mode == "wireframe" else 1.0)   # in wireframe, the lines behind it shown
            self.actors["cap"].SetVisibility(self.section["enabled"] and mode != "wireframe")
            self._dim_overlays()
        self._update_tag()
        self.stateChanged.emit()
        if render:
            self.render()

    WIRE_SELECTED = 0.45                                 # the selected face's opacity in wireframe
    HEAD_LIGHT, TOP_LIGHT, TOP_ELEV = 0.75, 0.3, 50.0   # intensities, and the second light's angle above the view
    SOLID_AMBIENT = 0.12                                 # the model's own light: no face of it goes dark

    def _lights(self):
        """B-247: the camera's light alone left top faces dark in the iso view (C2E, C2A: the top at 0.42 of the
        front, 73 against 174 of 255). A second light comes from above the viewer, TOP_ELEV over the view direction,
        and moves with the camera as the first does, and the model has a little light of its own (SOLID_AMBIENT).
        C2E's iso view: top 128, front 156, side 125. A face seen square: 242, before 231. Tuned on the screenshots
        of 3.12 (the batch report)."""
        self.head_light = vtkLight()
        self.head_light.SetLightTypeToHeadlight()
        self.head_light.SetIntensity(self.HEAD_LIGHT)
        self.top_light = vtkLight()
        self.top_light.SetLightTypeToCameraLight()       # camera coordinates: the camera at +z, its up +y
        e = np.radians(self.TOP_ELEV)
        self.top_light.SetPosition(0.0, float(np.sin(e)), float(np.cos(e)))
        self.top_light.SetFocalPoint(0.0, 0.0, 0.0)
        self.top_light.SetPositional(False)
        self.top_light.SetIntensity(self.TOP_LIGHT)
        self.ren.AddLight(self.head_light)               # lights added: the renderer makes no light of its own
        self.ren.AddLight(self.top_light)

    def set_up(self, axis: int, floor: str | None = None, sign: int = 1):
        """The up axis the views use; with a floor it comes from the floor (the selector is then locked) and points
        from the floor into the cabinet: sign -1 for a floor on the axis' + side (B-305)."""
        self.up_axis, self.up_sign = int(axis), (-1 if floor and sign < 0 else 1)
        for k in range(3):                               # a locked selector names the signed axis
            self.up_box.setItemText(k, f"{up_name(k, self.up_sign if k == self.up_axis else 1)} up")
        self.up_box.setCurrentIndex(self.up_axis)
        self.up_box.setEnabled(floor is None)
        self.up_box.setToolTip(f"Up axis {up_name(self.up_axis, self.up_sign)}: from {floor} into the cabinet" if floor
                               else "Up axis of the model: standard views, Floor default, polar planes")
        vw = views(self.up_axis, self.up_sign)
        self._view_tips()
        self.hud_desc["normal"] = f"{HUD_TIPS['normal'][1]}, {_axis_name(vw['top'][0]).upper()}"
        self._hud_tips()

    def set_button_actions(self, acts: dict):
        """The window's actions behind the bar's buttons, {button key: QAction}: each tip 'Name (shortcut): what it
        does' takes its key from the action, and follows it when the action changes."""
        for a in self.button_actions.values():
            a.changed.disconnect(self._hud_tips)
        self.button_actions = dict(acts)
        for a in self.button_actions.values():
            a.changed.connect(self._hud_tips)
        self._hud_tips()

    def _hud_tips(self):
        from shiboken6 import isValid
        for key, (name, _d) in HUD_TIPS.items():
            b = self.buttons.get(key)
            if b is None:
                continue
            desc = self.hud_desc.get(key, "")
            a = self.button_actions.get(key)
            a = a if a is not None and isValid(a) else None
            tip = theme.command_tip(a, desc, name) if a is not None else (f"{name}: {desc}" if desc else name)
            if b.toolTip() != tip:
                b.setToolTip(tip)

    def set_view_actions(self, acts: dict):
        """The standard views in the Iso button's drop-down: {name: QAction}; the window's actions carry the keys
        Ctrl+1..7, which the menu shows."""
        self.view_actions = dict(acts)
        self.view_menu.clear()
        for nm in VIEW_ORDER:
            self.view_menu.addAction(self.view_actions[nm])
        self._view_tips()

    def _view_tips(self):
        vw = views(self.up_axis, self.up_sign)
        for nm, a in self.view_actions.items():
            a.setToolTip("A defined mouth, else a driver facing out, is the left-hand face" if nm == "iso" else
                         f"View from {_axis_name(vw[nm][0]).upper()}")

    def _iso_direction(self):
        """Isometric with iso_face on the left: the standard iso turned about the up axis by quarter turns until the
        face's outward normal, snapped to a horizontal model axis, is its front. A face underneath: the standard iso
        seen from below, so the face is in sight (V5: PORTED8, SEALED1 and PORTED7 drawn Z-up showed only their backs).
        None: the standard iso (no face, or one facing up)."""
        if self.iso_face is None:
            return None
        right, up, front = frame(self.up_axis, self.up_sign)
        n = np.asarray(self.iso_face[0], float)
        wr, wu, wf = VIEWS["iso"][0]
        if float(n @ up) < -np.sqrt(0.5):                # underneath: from below
            return wf * front + wr * right - wu * up
        if float(n @ up) > np.sqrt(0.5):                 # on top: the standard iso sees it
            return None
        f = max((front, right, -front, -right), key=lambda a: float(a @ n))
        d = wf * f + wr * np.cross(up, f) + wu * up      # front 1.3 : side 1.0 : up 0.55 as the standard iso
        return d if float(d @ n) > 0 else None

    def set_view(self, name):
        if self.doc is None:
            return
        direction, up = views(self.up_axis, self.up_sign)[name]
        if name == "iso":
            d = self._iso_direction()
            direction = direction if d is None else d
        b = self.doc.bbox * 1e3
        c = (b[:3] + b[3:]) / 2
        cam = self.ren.GetActiveCamera()
        cam.SetFocalPoint(*c)
        cam.SetPosition(*(c + np.asarray(direction, float) / np.linalg.norm(direction) * np.linalg.norm(b[3:] - b[:3]) * 3))
        cam.SetViewUp(*up)
        self.view_name = name
        self.fit()

    FILL = 0.8                                       # the model fills this share of the view after Fit

    def set_perspective(self, on: bool):
        """Perspective or parallel projection (the default, as in CAD: sizes and parallel edges read true)."""
        cam = self.ren.GetActiveCamera()
        if bool(on) != (not cam.GetParallelProjection()):
            d = float(np.linalg.norm(np.asarray(cam.GetPosition()) - np.asarray(cam.GetFocalPoint())))
            if on:                                       # the same framing: distance from the parallel scale
                cam.SetParallelProjection(False)
                f = np.asarray(cam.GetFocalPoint())
                dn = (np.asarray(cam.GetPosition()) - f) / max(d, 1e-9)
                cam.SetPosition(*(f + dn * cam.GetParallelScale() / np.tan(np.radians(cam.GetViewAngle() / 2))))
            else:
                cam.SetParallelScale(d * np.tan(np.radians(cam.GetViewAngle() / 2)))
                cam.SetParallelProjection(True)
        self.buttons["persp"].setChecked(bool(on))
        self.ren.ResetCameraClippingRange()
        self.stateChanged.emit()
        self.render()

    def normal_to(self, tag=None):
        """Look straight at a flat face (SolidWorks Normal To): the given or selected one, from the side the camera
        is on; when the view is already normal to it, from the other side. No flat face: the Top view."""
        if self.doc is None:
            return
        if tag is None:
            tag = next((t for t in self.selected if self._planar(t)), None)
        if tag is None or tag not in self.doc.faces:
            self.set_view("top")
            return
        f = self.doc.faces[tag]
        n = np.asarray(f.normal, float)
        n /= np.linalg.norm(n)
        cam = self.ren.GetActiveCamera()
        d = np.asarray(cam.GetPosition()) - np.asarray(cam.GetFocalPoint())
        d /= max(np.linalg.norm(d), 1e-9)
        if d @ n < 0:
            n = -n
        if d @ n > 0.999:                                # already normal to it: turn round
            n = -n
        up = np.asarray(cam.GetViewUp(), float)
        up = up - (up @ n) * n
        if np.linalg.norm(up) < 1e-6:
            up = np.eye(3)[int(np.argmin(np.abs(n)))]
            up = up - (up @ n) * n
        # snap the view-up to the nearest model axis lying in the face's plane (VM5: the view landed at an angle)
        upn = up / max(np.linalg.norm(up), 1e-9)
        cands = [p / np.linalg.norm(p) for p in (sg * np.eye(3)[k] - (sg * np.eye(3)[k] @ n) * n
                                                 for k in range(3) for sg in (1.0, -1.0)) if np.linalg.norm(p) > 0.9]
        if cands:
            up = max(cands, key=lambda p: float(p @ upn))
        b = self.doc.bbox * 1e3
        c = np.asarray(f.centre, float) * 1e3
        cam.SetFocalPoint(*c)
        cam.SetPosition(*(c + n * np.linalg.norm(b[3:] - b[:3]) * 3))
        cam.SetViewUp(*(up / np.linalg.norm(up)))
        self.view_name = None
        self.fit()

    def fit(self):
        if self.doc is not None:                     # frame the model, not the floor or ears
            b = self.doc.bbox * 1e3
            self.ren.ResetCamera(b[0], b[3], b[1], b[4], b[2], b[5])
            self._tighten(b)
            self._below_hud()
        else:
            self.ren.ResetCamera()
        self.ren.ResetCameraClippingRange()
        self.render()

    def _below_hud(self):
        """The model centred in the part of the view under the toolbar and the section bar (audit C4): the camera's
        window centre moves up by the bar's height."""
        h = max(self.vtk.height(), 1)
        bar = self.hud.sizeHint().height() if hasattr(self, "hud") else 0
        if self.secbar.isVisible() is False and bar > 40:
            bar = 34                                     # the section bar's room is kept only while it is open
        self.ren.GetActiveCamera().SetWindowCenter(0.0, min(bar / h, 0.3))

    def _tighten(self, b):
        """ResetCamera frames the bounding sphere, which leaves a box small in the view: move in until the
        box's projected corners fill FILL of the view (two passes for the perspective)."""
        w, h = self.ren.GetSize()
        if w < 10 or h < 10:
            return
        corners = [(x, y, z) for x in (b[0], b[3]) for y in (b[1], b[4]) for z in (b[2], b[5])]
        cam = self.ren.GetActiveCamera()
        for _ in range(2):
            xs, ys = [], []
            for c in corners:
                self.ren.SetWorldPoint(*c, 1.0)
                self.ren.WorldToDisplay()
                x, y, _ = self.ren.GetDisplayPoint()
                xs.append(x)
                ys.append(y)
            span = max((max(xs) - min(xs)) / w, (max(ys) - min(ys)) / h)
            if span <= 0:
                return
            if cam.GetParallelProjection():
                cam.Zoom(min(self.FILL / span, 4.0))     # parallel: the scale, not the distance, frames the model
            else:
                cam.Dolly(min(self.FILL / span, 4.0))
            self.ren.ResetCameraClippingRange()

    # ---- section -------------------------------------------------------------------------
    def set_section(self, enabled=None, axis=None, value=None, origin=None, normal=None):
        """Section plane: axis 0-2 with a position (mm), or axis 3 = the plane through `origin` (mm) with
        `normal`, moved by `value` (mm) along the normal."""
        if enabled is not None:
            self.section["enabled"] = bool(enabled)
            self.buttons["section"].setChecked(bool(enabled))
            if not enabled:
                self.secbar.setVisible(False)
                if "sec_arrow" in self.actors:
                    self.ren.RemoveActor(self.actors.pop("sec_arrow"))
        if normal is not None:
            n = np.asarray(normal, float)
            self.section.update(origin=[float(x) for x in origin], normal=list(n / np.linalg.norm(n)))
            self.sec_axis.model().item(3).setEnabled(True)
            axis = 3
            value = 0.0 if value is None else value
        if axis is not None and axis != self.section["axis"]:
            if axis == 3 and self.section["normal"] is None:
                axis = self.section["axis"]
            self.section["axis"] = int(axis)
            if self.doc is not None and value is None:
                lo, hi = self._axis_range(axis)
                self.section["value"] = 0.0 if axis == 3 else float((lo + hi) / 2)
        if value is not None:
            self.section["value"] = float(value)
        self._sync_section_controls()
        if "sec_arrow" in self.actors and not getattr(self, "_drag_from", None):
            self._show_arrow()
        self._apply_section()
        self._update_tag()
        self.stateChanged.emit()
        self.sectionChanged.emit()
        self.render()

    def section_plane(self):
        """(point in mm, unit normal) of the current section plane (the normal flipped by Flip)."""
        ax, val = self.section["axis"], self.section["value"]
        sg = -1.0 if self.section.get("flip") else 1.0
        if ax == 3:
            n = np.asarray(self.section["normal"], float)
            return np.asarray(self.section["origin"], float) + n * val, n * sg
        n = np.zeros(3)
        n[ax] = 1.0
        return n * val, n * sg

    # ---- the section tool panel ---------------------------------------------------------------
    def open_section_tool(self):
        """Turn the section on and show its panel (the state before is kept for Cancel): on the selected flat face
        when there is one, else on the user's last section (VM 21.11), else on the front plane through the middle of
        the model. A drag arrow on the plane moves it along its normal. While the panel is open a click on a flat face
        takes that face's plane (_clicked)."""
        self._sec_before = {k: (list(v) if isinstance(v, list) else v) for k, v in self.section.items()}
        self.section["flip"] = False
        face = next((t for t in self.selected if self._planar(t)), None) if self.doc is not None else None
        last = self._sec_last if self.doc is not None else None
        if face is not None:
            f = self.doc.faces[face]
            self.set_section(enabled=True, origin=np.asarray(f.centre) * 1e3, normal=f.normal, value=0.0)
            self.facePicked.emit(-1)                     # the face is the section's now, not a selection for the next tool
        elif last is not None:                           # the section turned off before: back on as it was, not the
            self.section["flip"] = bool(last.get("flip"))   # front plane (VM 21.11)
            if last["axis"] == 3 and last.get("normal") is not None:
                self.set_section(enabled=True, origin=last["origin"], normal=last["normal"], value=last["value"])
            else:
                self.set_section(enabled=True, axis=min(int(last["axis"]), 2), value=last["value"])
        elif self.doc is not None:
            self.secbar.setVisible(True)
            self._sec_plane_button("front")
        else:
            self.set_section(enabled=True)
        self.secbar.setVisible(True)
        self._sync_section_controls()
        self._show_arrow()

    def _remember_section(self):
        """The user's section as it is now: the one the section tool opens on after the section was turned off."""
        if self.section["enabled"]:
            self._sec_last = {k: (list(v) if isinstance(v, list) else v) for k, v in self.section.items()}

    def section_ok(self):
        self._end_face_pick()
        self.secbar.setVisible(False)
        self._remember_section()
        self._show_arrow()
        self.userSectionChanged.emit("ok")

    def section_cancel(self):
        self._end_face_pick()
        b = getattr(self, "_sec_before", None)
        if b is not None:
            self.section.update(b)
            self.set_section(enabled=b["enabled"])
        self.secbar.setVisible(False)
        self._show_arrow()
        self.userSectionChanged.emit("cancel")

    def section_off(self):
        """The user turns the section off (HUD button, View > Section, key S). Turned on again, it comes back as it
        was (VM 21.11)."""
        self._remember_section()
        self.set_section(enabled=False)
        self.userSectionChanged.emit("off")

    # ---- the drag arrow on the section plane (while the section tool is open) ----------------------
    def _arrow_frame(self):
        """(base point mm, unit normal, length mm) of the arrow: at the model's centre projected onto the plane."""
        o, n = self.section_plane()
        b = self.doc.bbox * 1e3
        c = (b[:3] + b[3:]) / 2
        base = c - ((c - o) @ n) * n
        return base, n, float(np.linalg.norm(b[3:] - b[:3])) * 0.12

    def _show_arrow(self):
        from vtkmodules.vtkFiltersSources import vtkArrowSource
        a = self.actors.get("sec_arrow")
        if a is not None:
            self.ren.RemoveActor(a)
            self.actors.pop("sec_arrow")
        if self.doc is None or not ((self.secbar.isVisible() or self.plane_arrow) and self.section["enabled"]):
            self.render()
            return
        base, n, L = self._arrow_frame()
        src = vtkArrowSource()
        src.SetTipResolution(24)
        src.SetShaftResolution(16)
        src.SetShaftRadius(0.06)
        src.SetTipRadius(0.16)
        t = vtkTransform()
        t.Translate(*base)
        xhat = np.array([1.0, 0.0, 0.0])                 # vtkArrowSource points along +x
        rot = np.cross(xhat, n)
        ang = np.degrees(np.arccos(np.clip(xhat @ n, -1, 1)))
        if np.linalg.norm(rot) > 1e-9:
            t.RotateWXYZ(ang, *rot)
        elif ang > 90:
            t.RotateWXYZ(180, 0, 0, 1)
        t.Scale(L, L, L)
        tf = vtkTransformFilter()
        tf.SetTransform(t)
        tf.SetInputConnection(src.GetOutputPort())
        tf.Update()
        a = self._actor(tf.GetOutput(), (1.0, 0.55, 0.0) if self._arrow_hot else (0.15, 0.75, 0.95), pickable=True)
        a.SetUseBounds(False)
        self.actors["sec_arrow"] = a
        self.ren.AddActor(a)
        self.render()

    def _ray(self, x, y):
        pts = []
        for z in (0.0, 1.0):
            self.ren.SetDisplayPoint(x, y, z)
            self.ren.DisplayToWorld()
            w = self.ren.GetWorldPoint()
            pts.append(np.array(w[:3]) / w[3])
        d = pts[1] - pts[0]
        return pts[0], d / np.linalg.norm(d)

    def _along(self, x, y, base, n):
        """Position along the line base + s n closest to the mouse ray at (x, y) (mm)."""
        p0, d = self._ray(x, y)
        w0 = base - p0
        b_ = n @ d
        den = 1 - b_ * b_
        if den < 1e-9:
            return None
        return float((b_ * (d @ w0) - (n @ w0)) / den)

    def _arrow_press(self, x, y):
        a = self.actors.get("sec_arrow")
        if a is None:
            return False
        self.list_picker.InitializePickList()
        self.list_picker.AddPickList(a)
        if not self.list_picker.Pick(x, y, 0, self.ren):
            return False
        base, n, _ = self._arrow_frame()
        s0 = self._along(x, y, base, n)
        if s0 is None:
            return False
        self._drag_from = (base, n, s0, self.section["value"], -1.0 if self.section.get("flip") else 1.0)
        self._set_arrow_hot(True)
        return True

    def _arrow_drag(self, x, y):
        base, n, s0, v0, sg = self._drag_from
        s = self._along(x, y, base, n)
        if s is None:
            return
        self.set_section(value=v0 + sg * (s - s0))         # the value runs along the unflipped normal
        self._show_arrow()

    def _arrow_release(self):
        self._drag_from = None
        self._set_arrow_hot(False)

    def _arrow_at(self, x, y) -> bool:
        a = self.actors.get("sec_arrow")
        if a is None:
            return False
        self.list_picker.InitializePickList()
        self.list_picker.AddPickList(a)
        return bool(self.list_picker.Pick(x, y, 0, self.ren))

    def _set_arrow_hot(self, on):
        """The drag arrow in orange while the mouse is on it or drags it (it will move), else blue."""
        if bool(on) == self._arrow_hot:
            return
        self._arrow_hot = bool(on)
        a = self.actors.get("sec_arrow")
        if a is not None:
            a.GetProperty().SetColor(*((1.0, 0.55, 0.0) if on else (0.15, 0.75, 0.95)))
            self.render()

    def flip_section(self):
        self.section["flip"] = not self.section.get("flip")
        if "sec_arrow" in self.actors:
            self._show_arrow()
        self._apply_section()
        self.stateChanged.emit()
        self.sectionChanged.emit()
        self.render()

    def _sec_plane_button(self, key):
        """Face: the next click on a flat face sets the plane; Front / Top / Right: the standard planes of the up axis."""
        if self.doc is None:
            return
        if key == "face":
            self._sec_pick_before = (self.pick_mode, self.pick_callback)
            self.set_pick_mode("plane_face", self._sec_face_picked)
            self.hoverInfo.emit("Section: click a flat face. The section snaps to its plane.")
            return
        self._end_face_pick()
        r, u, f = frame(self.up_axis, self.up_sign)
        vec = {"front": f, "top": u, "right": r}[key]
        k = int(np.argmax(np.abs(vec)))
        lo, hi = self._axis_range(k)
        # the kept half lies behind the plane as seen from that view (SolidWorks): the Front plane of a Z-up model
        # (front -Y) keeps +Y, so the Front view looks onto the cut and the section plot, not the outside wall (B-070)
        self.section["flip"] = bool(vec[k] < 0)
        self.set_section(enabled=True, axis=k, value=float((lo + hi) / 2))

    def _sec_face_picked(self, tag):
        f = self.doc.faces[tag]
        self._end_face_pick()
        self.set_section(enabled=True, origin=np.asarray(f.centre) * 1e3, normal=f.normal, value=0.0)

    def _end_face_pick(self):
        prev = getattr(self, "_sec_pick_before", None)
        if prev is not None:
            self._sec_pick_before = None
            self.set_pick_mode(*prev)

    def _sync_section_controls(self):
        for w in (self.sec_axis, self.sec_slider, self.sec_value):
            w.blockSignals(True)
        self.sec_axis.setCurrentIndex(self.section["axis"])
        ax = self.section["axis"]
        if hasattr(self, "sec_btns"):                    # which plane button matches the plane
            r, u, f = frame(self.up_axis, self.up_sign)
            match = "face" if ax == 3 else next((k for k, vec in (("front", f), ("top", u), ("right", r))
                                                 if int(np.argmax(np.abs(vec))) == ax), None)
            for k in ("face", "front", "top", "right"):
                self.sec_btns[k].setAutoExclusive(False)
                self.sec_btns[k].setChecked(k == match)
                self.sec_btns[k].setAutoExclusive(True)
        self.sec_value.setValue(self.section["value"])
        self.sec_value.setPrefix("offset " if self.section["axis"] == 3 else "")
        if self.doc is not None:
            lo, hi = self._axis_range(self.section["axis"])
            self.sec_slider.setValue(int(round((self.section["value"] - lo) / max(hi - lo, 1e-9) * 1000)))
        for w in (self.sec_axis, self.sec_slider, self.sec_value):
            w.blockSignals(False)

    CUT_INSET_MM = 0.05              # the drawn cut this far inside the kept side of the section plane (B-223)

    def _apply_section(self):
        if self.doc is None:
            return
        on = self.section["enabled"]
        o, n = self.section_plane()
        # B-223: a plane on a model face (offset 0) cut that face's long thin triangles half and half by round-off,
        # drawn as light wedges beside the cap. The drawn cut lies a hair inside the kept side, so the face goes whole.
        self.plane.SetOrigin(*(o - n * self.CUT_INSET_MM))
        self.plane.SetNormal(*(-n))                         # keep the part below the plane, look into the cut
        self.plane_tol.SetOrigin(*(o + n * 1.0))
        self.plane_tol.SetNormal(*(-n))
        for a in [self.actors[k] for k in ("solid", "edges", "highlight")] + list(getattr(self, "overlay_clip", [])):
            m = a.GetMapper()
            m.RemoveAllClippingPlanes()
            if on:
                m.AddClippingPlane(self.plane)
        for a in self._clipped_overlays():
            self._clip(a)
        self._clip_paths()
        cap = vtkPolyData()
        if on:                                             # B-223: each outer loop with its holes, area-checked
            from .section_cap import section_cap
            cap = section_cap(self.closed, self.plane)
        self.actors["cap"].GetMapper().SetInputData(cap)
        self.actors["cap"].SetVisibility(on and self.mode != "wireframe")
        self.cap_area_mm2 = self._area(cap)
        self._cap_tri = None                              # the cap's triangles: drawn, so in the hit test (09.11 P4)
        if cap.GetNumberOfPolys():
            P = vtk_to_numpy(cap.GetPoints().GetData()).astype(float)
            C = vtk_to_numpy(cap.GetPolys().GetConnectivityArray()).reshape(-1, 3)
            self._cap_tri = (P[C[:, 0]], P[C[:, 1]] - P[C[:, 0]], P[C[:, 2]] - P[C[:, 0]])

    def _clipped_overlays(self):
        """Previews and highlights drawn on the model: cut by the section like the model (not floating over it)."""
        out = []
        for k in ("preview", "air", "plate", "element", "marks"):   # (driver glyphs: never cut, the motor shows)
            a = self.actors.get(k)
            out += a if isinstance(a, list) else ([a] if a is not None else [])
        return out + list(getattr(self, "_glyph_motors", []))   # B-236: a motor in the cut-away half is not drawn

    def _clip_paths(self):
        """The path tubes, balls and field colours cut by the section one tube radius past the plane: a line on the
        plane shows whole, the removed half's lines do not float in front of the cut (P6). Labels are not cut."""
        from vtkmodules.vtkCommonDataModel import vtkPlane
        on = self.section["enabled"] and self.doc is not None
        if on:
            o, n = self.section_plane()
            size = float(np.linalg.norm(self.doc.bbox[3:] - self.doc.bbox[:3]) * 1e3)
            r = size * 0.0045 * float(getattr(self, "path_scale", 1.0) or 1.0)
            if not hasattr(self, "plane_paths"):
                self.plane_paths = vtkPlane()
            self.plane_paths.SetOrigin(*(o + n * r))
            self.plane_paths.SetNormal(*(-n))
        for a in self.path_actors:
            if isinstance(a, vtkFollower):
                continue
            m = a.GetMapper()
            if m is None or not hasattr(m, "AddClippingPlane"):
                continue
            m.RemoveAllClippingPlanes()
            if on:
                m.AddClippingPlane(self.plane_paths)

    def _clip(self, a):
        m = a.GetMapper()
        m.RemoveAllClippingPlanes()
        if self.section["enabled"]:
            m.AddClippingPlane(self.plane_tol)

    @staticmethod
    def _area(pd):
        if pd.GetNumberOfPolys() == 0:
            return 0.0
        P = vtk_to_numpy(pd.GetPoints().GetData())
        C = vtk_to_numpy(pd.GetPolys().GetConnectivityArray()).reshape(-1, 3)
        return float(0.5 * np.linalg.norm(np.cross(P[C[:, 1]] - P[C[:, 0]], P[C[:, 2]] - P[C[:, 0]]), axis=1).sum())

    # ---- picking and selection ---------------------------------------------------------------
    def _clicked(self, x, y):
        if self._alt_click:                              # Alt+click: hide the face in front (SolidWorks)
            f = self.faces_under(x, y)
            if f:
                self.hide_face(f[0][0])
            return
        if self.pick_mode == "section" and self.pick_callback:   # the section plot's probes: a click anywhere, its
            self.pick_callback(self.section_point(x, y), (x, y))  # label goes off the model too (the user, 8.12)
            return
        if self.secbar.isVisible() and self.doc is not None and self.pick_mode != "plane_face":
            tag = self.pick_display(x, y)                # the section tool open: a flat face clicked is the section's
            if tag >= 0 and self._planar(tag):           # plane, as in SolidWorks (VM 21.11)
                self._sec_face_picked(tag)
                return
        cb = self.pick_callback
        if cb and self.pick_mode != "face" and not self._model_at(x, y):
            from PySide6.QtWidgets import QApplication   # empty space: a plain click clears the tool's selection
            if not QApplication.keyboardModifiers() & Qt.ControlModifier:   # (SolidWorks); Ctrl keeps it
                self.emptyClicked.emit()
            return
        if self.pick_mode == "auto" and cb:              # what is under the cursor (Tab: the next one behind)
            c = self._auto_pick(x, y)
            if c is not None:
                self.last_pick = (c[0], c[1])            # which edge / face / piece: a second click deselects
                self.last_pick_point = np.asarray(c[3], float) * 1e-3   # where on it (m)
                self._held_call(cb, c[0], c[3] * 1e-3 if c[0] == "edge" else c[1])
            return
        if self.pick_mode == "opening" and cb:
            k = self.opening_at(x, y)
            if k is not None and not self.openings[k]["used"]:
                self._held_call(cb, self.openings[k]["index"])
            return
        if self.pick_mode == "edge" and cb:
            p = self.edge_point(x, y)
            if p is not None:
                self._held_call(cb, p)
            return
        if self.pick_mode == "rim" and cb:             # a rim (edge index, point m) or a tube wall (face tag)
            i = self._edge_at(x, y)
            if i is not None:
                cb("edge", (i, self._candidates[self._cycle % len(self._candidates)][1] * 1e-3))
                return
            tag = self.pick_display(x, y)
            if tag >= 0 and not self._planar(tag):
                cb("face", tag)
            return
        if self.pick_mode in ("plane_face", "solid_face") and cb:
            tag = self._filtered_face(x, y)
            if tag >= 0 and (self.pick_mode == "solid_face" or self._planar(tag)):
                cb(tag)
            return
        if self.pick_mode == "pieces" and cb:
            i = self.piece_at(x, y)
            if i is not None:
                cb(i)
            return
        self.facePicked.emit(self.pick_display(x, y))

    def auto_candidates(self, x, y):
        """Everything a click at (x, y) can take in the "auto" mode, front to back: [(kind, value, depth mm, point
        mm)] with ("piece", i) for a shown piece of air on the plane, ("edge", i) for an edge within EDGE_PX (edges
        toggle) and ("face", tag) for every flat face the view ray crosses (surfaces toggle), hidden ones included,
        so that Tab reaches surfaces deep in a pocket. The section's removed half does not count.
        Shaded modes (09.11 P4): what is drawn first decides. The first drawn surface is the nearest face or section
        cap under the cursor; an item is in front when it is no deeper than that plus max(0.5 mm, 2 px), an edge also
        when it bounds the first face, and an edge must be drawn at its own pixel. Items behind follow, nearest
        first (Tab). self._n_front: how many lead the list (0: the cap, or nothing takeable, is in front).
        Wireframe (faces not drawn): the edges under the cursor first, nearest on screen, as before."""
        self._n_front = 0
        if self.doc is None:
            return []
        out = []
        i = self.piece_at(x, y)
        if i is not None:
            q = self.section_point(x, y)
            if q is not None:
                out.append(("piece", i, float(self._depth(q * 1e3)[0]), q * 1e3))
        ec = self.edge_candidates(x, y, occlude=False) if self.geo_edges else []
        faces = [(t, dep, pt) for t, dep, pt in (self.faces_under(x, y) if self.geo_faces else [])
                 if self.geo_curved or self._planar(t)]
        if self.mode == "wireframe":                   # faces are not drawn: the edges under the cursor come first
            d0 = min((float(self._depth(pt)[0]) for _, pt in ec), default=0.0)
            out += [("edge", e, d0 + 1e-6 * k, pt) for k, (e, pt) in enumerate(ec)]
            out += [("face", t, dep, pt) for t, dep, pt in faces]
            tol = 0.004 * np.linalg.norm(self.doc.bbox[3:] - self.doc.bbox[:3]) * 1e3
            rank = {"piece": 0, "edge": 1, "face": 2}
            out.sort(key=lambda c: (c[0] != "edge", round(c[2] / tol), rank[c[0]], c[2]))
            self._n_front = len(out)
            return out
        first, what = self.first_drawn(x, y)
        lim = first + self._pick_tol(first if np.isfinite(first) else None)
        face0 = what[1] if what and what[0] == "face" else None
        front, behind = [], []
        for c in out:                                  # a piece of air on the plane
            (front if c[2] <= lim else behind).append(c)
        if ec:
            P = np.array([pt for _, pt in ec], float)
            deps = self._depth(P)
            vis = self._visible(P, deps, edges=[e for e, _ in ec])
            for k, (e, pt) in enumerate(ec):
                dep = float(deps[k])
                c = ("edge", e, dep, pt)
                if vis[k] and (dep <= lim or (face0 is not None and face0 in self.edge_faces.get(e, ()))):
                    front.append(c)
                else:
                    behind.append(c)
        for t, dep, pt in faces:
            (front if dep <= lim else behind).append(("face", t, dep, pt))
        rank = {"piece": 0, "edge": 1, "face": 2}
        tier = self._depth_tiers([c[2] for c in front if c[0] == "edge"])
        front.sort(key=lambda c: (rank[c[0]], tier(c[2]) if c[0] == "edge" else 0))   # stable: edges nearest the
        behind.sort(key=lambda c: c[2])                  # camera first, then as listed (loops, nearest on screen; R14)
        self._n_front = len(front)
        return front + behind

    def _depth_tiers(self, deps):
        """Depth tier of an edge among the edges in front (R14): 0 within max(2 mm, 2 px) of the nearest, 1 the next
        band, ...; edges in one tier keep their order (closed loops first, nearest on screen)."""
        d0 = min(deps, default=0.0)
        band = max(2.0, self._pick_tol())
        return lambda d: int((d - d0) // band)

    def _pick_tol(self, depth=None) -> float:
        """Depth tolerance of "drawn first": max(0.5 mm, 2 px at that depth)."""
        cam = self.ren.GetActiveCamera()
        h = max(self.ren.GetSize()[1], 1)
        if cam.GetParallelProjection():
            px = 2.0 * cam.GetParallelScale() / h
        else:
            d = depth if depth is not None else cam.GetDistance()
            px = 2.0 * d * np.tan(np.radians(cam.GetViewAngle()) / 2) / h
        return max(0.5, 2.0 * px)

    @staticmethod
    def _ray_tris(p0, d, tri):
        """Ray parameter t of the triangles (A, E1, E2, ...) and the mask of those the ray p0 + t d crosses (t > 0)."""
        A, E1, E2 = tri[:3]
        pv = np.cross(d, E2)
        det = (E1 * pv).sum(1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = p0 - A
        u = (tv * pv).sum(1) * inv
        qv = np.cross(tv, E1)
        v = (qv @ d) * inv
        t = (E2 * qv).sum(1) * inv
        return t, ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)

    def _first_along(self, p0, d):
        """The first drawn surface along a ray: (t, ("face", tag) or ("cap", None)), or (inf, None). Faces on the
        section's removed half and hidden faces do not count; the section cap does (shaded modes)."""
        best, what = np.inf, None
        tri = getattr(self, "_tri", None)
        if tri is not None:
            t, hit = self._ray_tris(p0, d, tri)
            if self.hidden:
                hit &= ~np.isin(tri[3], list(self.hidden))
            idx = np.where(hit)[0]
            if len(idx) and self.section["enabled"]:
                o, n = self.section_plane()
                idx = idx[((p0 + t[idx, None] * d) - o) @ n <= 1e-6]
            if len(idx):
                k = idx[np.argmin(t[idx])]
                best, what = float(t[k]), ("face", int(tri[3][k]))
        cap = getattr(self, "_cap_tri", None)
        if cap is not None and self.section["enabled"] and self.mode != "wireframe":
            t, hit = self._ray_tris(p0, d, cap)
            if hit.any() and float(t[hit].min()) < best:
                best, what = float(t[hit].min()), ("cap", None)
        return best, what

    def first_drawn(self, x, y):
        """Depth (mm) of the first drawn surface under display (x, y) and what it is (("face", tag) / ("cap", None));
        (inf, None) over empty space."""
        if self.doc is None:
            return np.inf, None
        p0, d = self._ray(x, y)
        t, what = self._first_along(p0, d)
        if what is None:
            return np.inf, None
        return float(self._depth(p0 + t * d)[0]), what

    def _model_at(self, x, y) -> bool:
        """Anything of the model under display (x, y): a face, the cap, a shown piece of air, an edge."""
        if self.doc is None:
            return False
        if self.pieces and self.piece_at(x, y) is not None:
            return True
        if self.pick_mode == "opening" and self.openings and self.opening_at(x, y) is not None:
            return True                                  # (a through-opening: no face behind it)
        if self.mode == "wireframe" and self.faces_under(x, y):
            return True
        if self.mode != "wireframe" and self.first_drawn(x, y)[1] is not None:
            return True
        return bool(self.edge_candidates(x, y, occlude=False))

    WALL_TOL = 1.0                                   # mm: another surface this far in front of an edge hides it

    def _visible(self, P, deps=None, edges=None):
        """Whether world points P (mm) are drawn: nothing drawn in front of each along its own view ray (09.11 P4:
        each edge its own depth, not the nearest edge's). With `edges` (the edge index of each point) another
        surface hides it when more than WALL_TOL in front, at any zoom (R14: 2 px grew to 9.5 mm zoomed out and let
        a rim behind a 2 mm tube wall through); a face the edge bounds only beyond the pick tolerance (its own
        surface, tessellated, at a grazing angle near the silhouette)."""
        P = np.atleast_2d(np.asarray(P, float))
        if deps is None:
            deps = self._depth(P)
        cam = self.ren.GetActiveCamera()
        eye = np.asarray(cam.GetPosition(), float)
        par = cam.GetParallelProjection()
        dop = np.asarray(cam.GetDirectionOfProjection(), float)
        dop = dop / (np.linalg.norm(dop) or 1.0)
        out = np.ones(len(P), bool)
        for k, p in enumerate(P):
            if par:
                d, p0 = dop, p - dop * (abs(float(deps[k])) + 10.0)
            else:
                d = p - eye
                L = float(np.linalg.norm(d))
                if L < 1e-9:
                    continue
                d, p0 = d / L, eye
            t, what = self._first_along(p0, d)
            if what is None:
                continue
            tol = self._pick_tol(float(deps[k]))
            if edges is not None and not (what[0] == "face" and what[1] in self.edge_faces.get(edges[k], ())):
                tol = min(tol, max(self.WALL_TOL, 0.5))
            out[k] = float(deps[k]) <= float(self._depth(p0 + t * d)[0]) + tol
        return out

    def faces_under(self, x, y):
        """Faces the view ray through (x, y) crosses: [(tag, depth mm, point mm)], nearest first, one per face (its
        nearest crossing); not on the section's removed half."""
        if self.doc is None or getattr(self, "_tri", None) is None:
            return []
        p0, d = self._ray(x, y)
        A, E1, E2, F = self._tri
        pv = np.cross(d, E2)
        det = (E1 * pv).sum(1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = p0 - A
        u = (tv * pv).sum(1) * inv
        qv = np.cross(tv, E1)
        v = (qv @ d) * inv
        t = (E2 * qv).sum(1) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        if self.hidden:
            hit &= ~np.isin(F, list(self.hidden))
        idx = np.where(hit)[0]
        if not len(idx):
            return []
        P = p0 + t[idx, None] * d
        if self.section["enabled"]:
            o, n = self.section_plane()
            keep = (P - o) @ n <= 1e-6
            idx, P = idx[keep], P[keep]
        deps = self._depth(P) if len(P) else []
        best = {}
        for k, pt, dep in zip(idx, P, deps):
            tag = int(F[k])
            dep = float(dep)
            if tag not in best or dep < best[tag][0]:
                best[tag] = (dep, pt)
        return sorted(((tag, dp, pt) for tag, (dp, pt) in best.items()), key=lambda c: c[1])

    def _auto_pick(self, x, y):
        """The item a click takes: the first in front; Tab the next, then the items behind. With nothing takeable in
        front (the section cap, a filtered face) a click takes nothing and Tab reaches the items behind."""
        if (x, y) != getattr(self, "_cycle_pos", None):
            self._cycle, self._cycle_pos = 0, (x, y)
        c = self.auto_candidates(x, y)
        self._auto_list = c
        opts = c if (self._n_front or not c) else [None] + c
        self._auto_choice = opts[self._cycle % len(opts)] if opts else None
        return self._auto_choice

    def _auto_target(self, x, y):
        c = self._auto_pick(x, y)
        return (c[0], c[1]) if c is not None else (None, None)

    # ---- detected openings (the "opening" pick mode) ---------------------------------------------
    def set_openings(self, items):
        """Openings a click can take: [dict(index, centre m, normal, area m2, size m, used: owner or None)]. Each gets
        its outline from the model's edges in its plane (convex hull), filled for the hover highlight. All of them are
        drawn greyed while the list is set (the free ones lighter), so the user sees what can be taken."""
        self.openings = []
        for k in ("openings", "openings_used", "openings_lines"):
            a = self.actors.pop(k, None)
            if a is not None:
                self.ren.RemoveActor(a)
        if self.doc is None or self._seg is None:
            return
        A, B, _ = self._seg
        P = np.vstack([A, B])
        for it in items:
            c = np.asarray(it["centre"], float) * 1e3
            n = np.asarray(it["normal"], float)
            n = n / np.linalg.norm(n)
            u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
            u /= np.linalg.norm(u)
            w = np.cross(n, u)
            hull, fill = None, None
            if it.get("outline") is not None and len(it["outline"]) >= 3:   # the hole's own edge loop (V7)
                q = (np.asarray(it["outline"], float) * 1e3 - c) @ np.c_[u, w]
                holes = [(np.asarray(h, float) * 1e3 - c) @ np.c_[u, w] for h in it.get("covers") or ()]
                hull, fill = q, _fill_polygon(q, holes)
            if hull is None:                                   # no loop given: the model's edges round it (hull)
                R = 0.5 * float(np.linalg.norm(np.asarray(it.get("size") or [np.sqrt(it["area"] * 4 / np.pi)]))) * 1e3 * 1.08 + 1.0
                near = P[(np.abs((P - c) @ n) < 0.5) & (np.linalg.norm(P - c, axis=1) < R)]
                q = np.c_[(near - c) @ u, (near - c) @ w]
                if len(q) >= 3:
                    try:
                        from scipy.spatial import ConvexHull
                        h = ConvexHull(q)
                        hull = q[h.vertices]
                    except Exception:
                        hull = None
            if hull is None:                                   # no outline found: a disc of the same area
                r = np.sqrt(it["area"] / np.pi) * 1e3
                t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
                hull = np.c_[r * np.cos(t), r * np.sin(t)]
            if fill is None:
                fill = (hull, np.array([(0, k, k + 1) for k in range(1, len(hull) - 1)]))
            pts3 = c + hull[:, :1] * u + hull[:, 1:] * w
            fp3 = c + fill[0][:, :1] * u + fill[0][:, 1:] * w
            self.openings.append(dict(it, c=c, n=n, u=u, w=w, hull=hull, pd=_polydata(fp3, fill[1]), pts3=pts3,
                                      fill3=fp3, tris=fill[1]))
        if not self.openings:
            self.render()
            return
        for key, used, col, op_ in (("openings", False, (0.70, 0.74, 0.80), 0.8),
                                    ("openings_used", True, (0.30, 0.31, 0.34), 0.85)):
            sel = [o for o in self.openings if bool(o["used"]) == used]
            if not sel:
                continue
            pts, tris, n0 = [], [], 0
            for o in sel:
                P3 = o["fill3"] + o["n"] * 0.2                # just off the face, never hidden in it
                pts.append(P3)
                tris.append(np.asarray(o["tris"]) + n0)
                n0 += len(P3)
            a = self._actor(_polydata(np.vstack(pts), np.vstack(tris)), col)
            a.GetProperty().SetOpacity(op_)
            a.GetProperty().SetAmbient(1.0)                   # unlit: the same grey from any angle
            a.GetProperty().SetDiffuse(0.0)
            a.GetMapper().SetResolveCoincidentTopologyToPolygonOffset()
            a.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(-3, -3)
            self.actors[key] = a
            self.ren.AddActor(a)
        pts, lines, n0 = [], [], 0
        for o in self.openings:
            P3 = o["pts3"] + o["n"] * 0.2
            pts.append(P3)
            lines.append(list(range(n0, n0 + len(P3))) + [n0])
            n0 += len(P3)
        a = self._actor(_polydata(np.vstack(pts), lines=lines), (0.85, 0.87, 0.90), width=1.5)
        self.actors["openings_lines"] = a
        self.ren.AddActor(a)
        self.render()

    def opening_at(self, x, y):
        """Index (in self.openings) of the opening under the cursor, nearest first; Tab-cycling is the list's."""
        if not self.openings:
            return None
        p0, d = self._ray(x, y)
        best = None
        for k, op in enumerate(self.openings):
            den = d @ op["n"]
            if abs(den) < 1e-9:
                continue
            t = ((op["c"] - p0) @ op["n"]) / den
            if t <= 0:
                continue
            q = p0 + t * d - op["c"]
            q2 = np.array([q @ op["u"], q @ op["w"]])
            if _in_fill(op["fill3"], op["tris"], op["c"] + q2[0] * op["u"] + q2[1] * op["w"], op["u"], op["w"]):
                if best is None or t < best[0]:
                    best = (t, k)
        return None if best is None else best[1]

    def eventFilter(self, obj, ev):
        from PySide6.QtCore import QEvent
        if obj is self.vtk and ev.type() == QEvent.MouseButtonPress:   # VTK's Qt widget does not pass Alt on
            self._alt_click = bool(ev.modifiers() & Qt.AltModifier)
        if obj is self.vtk and ev.type() == QEvent.KeyPress and ev.key() == Qt.Key_Tab and \
                self.pick_mode in ("edge", "rim", "auto"):
            self.cycle_edges()
            return True
        if obj is self.vtk and ev.type() == QEvent.KeyPress and ev.key() == Qt.Key_Tab and \
                (self.pick_mode == "opening" or (self.pick_mode == "solid_face" and self.face_filter is not None)):
            self.tabPressed.emit()
            return True
        if obj is self.vtk and ev.type() == QEvent.KeyPress and ev.key() == Qt.Key_Escape:
            self.escapePressed.emit()
            return True
        if obj is self.vtk and ev.type() == QEvent.KeyPress and ev.key() == Qt.Key_Delete:
            self.deletePressed.emit()
            return True
        if ev.type() == QEvent.KeyPress and ev.key() in (Qt.Key_Return, Qt.Key_Enter) and self.secbar.isVisible() \
                and (obj is self.vtk or self.secbar.isAncestorOf(obj)):
            self.section_ok()                            # Enter accepts the section tool (the tick) (VM5)
            return True
        if obj is self.vtk and ev.type() in (QEvent.KeyPress, QEvent.ShortcutOverride) and self.pick_mode != "face" \
                and ev.key() in (Qt.Key_1, Qt.Key_2) and \
                not ev.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier) and \
                self.receivers(SIGNAL("methodKey(int)")) > 0:   # only a tool with Detected / Geometry takes them
            if ev.type() == QEvent.ShortcutOverride:     # the picker's 1 / 2, not the window's display modes 1 / 2
                ev.accept()                              # (the Section's face pick keeps those; Ctrl+1, Ctrl+2: the
                return True                              # standard views)
            self.methodKey.emit(ev.key() - Qt.Key_0)
            return True
        return super().eventFilter(obj, ev)

    def show_labels(self, items, scale=0.035):
        """Text labels in the view, facing the camera and drawn on top of the model (never hidden behind it):
        [(text, position mm, (r, g, b))]; [] clears them."""
        for a in self.label_actors:
            self.ren_top.RemoveActor(a)
        self.label_actors = []
        if self.doc is not None:
            size = np.linalg.norm(self.doc.bbox[3:] - self.doc.bbox[:3]) * 1e3
            for text, pos, col in items:
                vt = vtkVectorText()
                vt.SetText(text)
                m = vtkPolyDataMapper()
                m.SetInputConnection(vt.GetOutputPort())
                f = vtkFollower()
                f.SetMapper(m)
                f.SetScale(*([size * scale] * 3))
                f.SetPosition(*pos)
                f.SetCamera(self.ren.GetActiveCamera())
                f.GetProperty().SetAmbient(1.0)
                f.GetProperty().SetDiffuse(0.0)
                f.GetProperty().SetColor(*col)
                f.SetPickable(False)
                f.SetUseBounds(False)
                self.ren_top.AddActor(f)
                self.label_actors.append(f)
        self.render()

    def set_pick_mode(self, mode: str, callback=None):
        """What a click in the view does:
        "face" select faces; "edge" callback(point on the nearest edge, m); "plane_face" callback(tag of a flat
        face); "solid_face" callback(tag of any face); "opening" callback(index of a detected opening, see
        set_openings); "pieces" callback(index of a section piece, see show_pieces); "section" callback(point on the
        section plane m or None, the click in display px), anywhere in the view; "auto" callback("piece", i) / ("edge", point m) / ("face", tag of a flat face): what is under
        the mouse decides, front to back (auto_candidates; the geo_edges / geo_faces toggles), Tab the next; "rim" callback("edge", (edge index, point m)) or callback("face", tag of a curved face).  The edge, face and piece modes highlight what is under the mouse."""
        self.pick_mode, self.pick_callback = mode, callback
        if self.doc is not None:
            self.actors["edges"].SetPickable(mode in ("edge", "rim"))
        self.vtk.setCursor(Qt.CrossCursor if mode != "face" else Qt.ArrowCursor)
        self._hover_key = None
        self._set_hover(vtkPolyData())

    def pick_point(self, x, y):
        """World point (m) under the cursor on the model (surface or edge), or None."""
        if self.doc is None or not self.picker.Pick(x, y, 0, self.ren):
            return None
        return np.array(self.picker.GetPickPosition()) * 1e-3

    # ---- hover ----------------------------------------------------------------------------
    def _moved(self, x, y):
        if "sec_arrow" in self.actors and not getattr(self, "_drag_from", None):
            self._set_arrow_hot(self._arrow_at(x, y))
        self._hover_pos = (x, y)
        if not self._hover_timer.isActive():
            self._hover_timer.start()

    def _hover(self):
        if self.doc is None or self._hover_pos is None:
            return
        x, y = self._hover_pos
        key, pd = None, None
        info = ""
        if self.pick_mode in ("edge", "rim"):
            if (x, y) != getattr(self, "_cycle_pos", None):
                self._cycle, self._cycle_pos = 0, (x, y)
            i = self._edge_at(x, y)
            if i is not None:
                key, pd = ("edge", i), _polydata(self.edge_polys[i], lines=[range(len(self.edge_polys[i]))])
                info = self.edge_info(i)
            elif self.pick_mode == "rim":
                tag = self.pick_display(x, y)
                if tag >= 0 and not self._planar(tag):
                    key, pd = ("face", tag), self._face_polydata([tag])
                    info = f"Face {tag}, {self.doc.faces[tag].type}: click to take both end loops of this tube"
        elif self.pick_mode in ("plane_face", "solid_face"):
            tag = self._filtered_face(x, y)
            if tag >= 0 and (self.pick_mode == "solid_face" or self._planar(tag)):
                key, pd = ("face", tag), self._face_polydata([tag])
                if self.face_filter is not None and self.face_info:
                    info = self.face_info(tag)
        elif self.pick_mode == "pieces":
            i = self.piece_at(x, y)
            if i is not None:
                m = self.pieces[i]["mesh"]
                key, pd = ("piece", i), _polydata(m["points"] * 1e3, m["triangles"])
        elif self.pick_mode == "auto":
            c = self._auto_pick(x, y)
            more = len(self._auto_list) - (1 if c is not None else 0)
            tail = f". {more} more under the cursor (Tab)" if more > 0 else ""
            if c is None and more:
                info = f"Nothing selectable in front. {more} behind (Tab)"
            if c is not None and c[0] == "piece":
                m = self.pieces[c[1]]["mesh"]
                key, pd = ("piece", c[1]), _polydata(m["points"] * 1e3, m["triangles"])
                info = f"Piece {c[1] + 1} of air on the plane, {self.pieces[c[1]]['area'] * 1e4:.1f} cm²: click to take it{tail}"
            elif c is not None and c[0] == "edge":
                i = c[1]
                key, pd = ("edge", i), _polydata(self.edge_polys[i], lines=[range(len(self.edge_polys[i]))])
                info = self.edge_info(i).split(". ")[0] + tail
            elif c is not None:
                key, pd = ("face", c[1]), self._face_polydata([c[1]])
                f = self.doc.faces[c[1]]
                info = (f"Face {c[1]}, flat, {f.area * 1e4:.1f} cm²: click for a plane through it{tail}" if f.type == "Plane"
                        else f"Face {c[1]}, {f.type}: click to take both end loops of this tube{tail}")
        elif self.pick_mode == "opening":
            k = self.opening_at(x, y)
            if k is not None:
                op = self.openings[k]
                key, pd = ("opening", op["index"]), op["pd"]
                info = (f"Opening {op['label']}: used by {op['used']}" if op["used"] else
                        f"Opening {op['label']}: click to take it. Tab: the next in the list")
        if key != self._hover_key:
            self._hover_key = key
            self._set_hover(pd if pd is not None else vtkPolyData())
            self.render()
            self.hoverInfo.emit(info)
        self.cursorMoved.emit(self._cursor_point(x, y))

    def _set_hover(self, pd):
        a = self.actors.get("hover")
        if a is not None:
            a.GetMapper().SetInputData(pd)
            tri = pd.GetNumberOfPolys() > 0
            a.GetProperty().SetOpacity(0.9 if tri else 1.0)
            top = getattr(self, "_hover_top", None)
            if top is not None:
                top.GetMapper().SetInputData(vtkPolyData() if tri else pd)

    def _cursor_point(self, x, y):
        if self.pick_mode == "pieces" or (self.pick_mode == "section"):
            p = self.section_point(x, y)
            return None if p is None else p * 1e3
        if self.picker.Pick(x, y, 0, self.ren) and self.picker.GetActor() is not None:
            return np.array(self.picker.GetPickPosition())
        return None

    def hovered(self):
        """What the mouse is over in the current pick mode: ("edge", i), ("face", tag), ("piece", i) or None."""
        return self._hover_key

    EDGE_PX = 6                                      # edge pick sensitivity, screen pixels

    def _display(self, P):
        """Display coordinates (pixels) and camera distance of world points P (mm), shape (n, 3)."""
        cam = self.ren.GetActiveCamera()
        M = cam.GetCompositeProjectionTransformMatrix(self.ren.GetTiledAspectRatio(), -1, 1)
        T = np.array([[M.GetElement(i, j) for j in range(4)] for i in range(4)])
        H = np.c_[P, np.ones(len(P))] @ T.T
        ndc = H[:, :3] / H[:, 3:4]
        w, h = self.ren.GetSize()
        ox, oy = self.ren.GetOrigin()
        xy = np.c_[(ndc[:, 0] + 1) / 2 * w + ox, (ndc[:, 1] + 1) / 2 * h + oy]
        return xy, self._depth(P)

    def _depth(self, P):
        """Distance of points (mm) from the viewer: along the view direction in parallel projection (the view rays
        are parallel), else from the eye."""
        cam = self.ren.GetActiveCamera()
        P = np.atleast_2d(np.asarray(P, float))
        eye = np.asarray(cam.GetPosition())
        if cam.GetParallelProjection():
            return (P - eye) @ np.asarray(cam.GetDirectionOfProjection())
        return np.linalg.norm(P - eye, axis=1)

    def edge_candidates(self, x, y, occlude=True):
        """Edges within EDGE_PX of the cursor: [(edge index, point on it (mm))], closed loops first, of them those
        that bound the air before an outer rim round a flat face, then the nearest on screen (2 px steps), then nearest
        the camera. In shaded modes an edge hidden behind a face does not count; the section's removed half neither."""
        if self.doc is None or self._seg is None:
            return []
        A, B, E = self._seg
        a, da = self._display(A)
        b, db = self._display(B)
        q = np.array([x, y], float)
        ab = b - a
        t = np.clip(((q - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0.0, 1.0)
        dist = np.linalg.norm(a + t[:, None] * ab - q, axis=1)
        tol = self.EDGE_PX * self.vtk.devicePixelRatioF()
        near = np.where(dist <= tol)[0]
        if self.edge_hidden.any():
            near = near[~self.edge_hidden[E[near]]]
        if not len(near):
            return []
        P = A[near] + t[near, None] * (B[near] - A[near])
        depth = da[near] + t[near] * (db[near] - da[near])
        keep = np.ones(len(near), bool)
        if self.section["enabled"]:
            o, n = self.section_plane()
            keep &= (P - o) @ n <= 1e-6 * np.linalg.norm(self.doc.bbox[3:] - self.doc.bbox[:3]) * 1e3 + 1e-6
        best = {}
        for k in np.where(keep)[0]:
            i = int(E[near[k]])
            if i not in best or (dist[near[k]], depth[k]) < best[i][0]:
                best[i] = ((dist[near[k]], depth[k]), P[k])
        solid = getattr(self, "edge_solid", None)        # of the closed loops, those that bound the air first: a tube
        held = (lambda i: bool(solid[i])) if solid is not None and len(solid) == len(self.edge_polys) else \
            (lambda i: False)                            # end's bore before its outer rim (B-299)
        order = sorted(best, key=lambda i: (not self.edge_closed[i], held(i), round(best[i][0][0] / 2.0), best[i][0][1]))
        if occlude and self.mode != "wireframe" and order:   # shaded: only edges drawn at their own pixel (09.11 P4)
            vis = self._visible(np.array([best[i][1] for i in order]), np.array([best[i][0][1] for i in order]),
                                edges=order)
            order = [i for i, ok in zip(order, vis) if ok]
            tier = self._depth_tiers([best[i][0][1] for i in order])
            order.sort(key=lambda i: tier(best[i][0][1]))   # nearest the camera first (R14), stable
        return [(i, best[i][1]) for i in order]

    def _loop_holds_face(self, i) -> bool:
        """A closed loop that is the outer rim of a flat face it bounds: the face lies within the loop, so the loop
        encloses material, as a tube end's outer rim round its flat ring (B-299). A hole's loop has its face outside."""
        P = self.edge_polys[i]
        lo, hi = P.min(axis=0), P.max(axis=0)
        tol = max(0.5, 1e-3 * float(np.linalg.norm(hi - lo)))
        for t in self.edge_faces.get(i, ()):
            f = self.doc.faces.get(t)
            if f is None or f.type != "Plane":
                continue
            fb = np.asarray(f.bbox, float) * 1e3
            if np.all(fb[:3] >= lo - tol) and np.all(fb[3:] <= hi + tol):
                return True
        return False

    def _edge_at(self, x, y):
        c = self.edge_candidates(x, y)
        self._candidates = c
        if not c:
            return None
        return c[self._cycle % len(c)][0]

    def cycle_edges(self):
        """Tab: the next edge under the cursor."""
        self._cycle += 1
        self._hover_key = None
        self._hover()

    def edge_info(self, i) -> str:
        P = self.edge_polys[i]
        c = P.mean(axis=0) if self.edge_closed[i] else (P[0] + P[-1]) / 2
        if self.edge_closed[i]:
            r = float(np.mean(np.linalg.norm(P - c, axis=1)))
            what = f"closed loop, Ø{2 * r:.1f} mm"
        else:
            what = f"edge, {float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()):.1f} mm long"
        n = len(getattr(self, "_candidates", []))
        more = f". {n - 1} more under the cursor (Tab)" if n > 1 else ""
        return f"Edge {self.edge_tags[i]}: {what}, centre ({', '.join(f'{v:.0f}' for v in c)}) mm{more}"

    def edge_point(self, x, y):
        """Point (m) on the edge under the mouse, or on the model if no edge is close."""
        i = self._edge_at(x, y)
        if i is not None:
            return self._candidates[self._cycle % len(self._candidates)][1] * 1e-3
        return self.pick_point(x, y)

    def _planar(self, tag):
        f = self.doc.faces.get(tag) if self.doc else None
        return f is not None and f.type == "Plane"

    def _face_polydata(self, tags):
        d = self.doc.display
        m = np.isin(d["face"], tags)
        return _polydata(d["points"] * 1e3, d["triangles"][m])

    # ---- section pieces ----------------------------------------------------------------------
    def show_pieces(self, pieces, chosen=None):
        """Outline and fill the pieces of inside air a section plane cuts; they become pickable."""
        was = bool(getattr(self, "pieces", None))
        self.pieces = list(pieces or [])
        if self.doc is None:
            return
        if not was and not self.pieces and chosen is None:
            return                                       # none shown, none to show: no render (B-240: 3 per step)
        pts, tris, ids, n = [], [], [], 0
        for i, p in enumerate(self.pieces):
            m = p["mesh"]
            pts.append(m["points"] * 1e3)
            tris.append(m["triangles"] + n)
            ids.append(np.full(len(m["triangles"]), i, np.int32))
            n += len(m["points"])
        pd = vtkPolyData()
        if pts:
            pd = _polydata(np.vstack(pts), np.vstack(tris))
            arr = numpy_to_vtk(np.concatenate(ids), deep=True)
            arr.SetName("piece")
            pd.GetCellData().AddArray(arr)
        self.actors["pieces"].GetMapper().SetInputData(pd)
        self.actors["pieces"].SetPickable(bool(pts))
        fe = vtkFeatureEdges()
        fe.SetInputData(pd)
        fe.BoundaryEdgesOn()
        fe.FeatureEdgesOff()
        fe.ManifoldEdgesOff()
        fe.NonManifoldEdgesOff()
        fe.Update()
        self.actors["piece_lines"].GetMapper().SetInputData(fe.GetOutput() if pts else vtkPolyData())
        self.choose_piece(chosen)

    def choose_piece(self, i):
        """Highlight the chosen piece(s): an index, a list of indices, or None."""
        pd = vtkPolyData()
        idx = [] if i is None else ([i] if isinstance(i, (int, np.integer)) else list(i))
        idx = [k for k in idx if 0 <= k < len(self.pieces)]
        if idx:
            pts, tris, n = [], [], 0
            for k in idx:
                m = self.pieces[k]["mesh"]
                pts.append(m["points"] * 1e3)
                tris.append(m["triangles"] + n)
                n += len(m["points"])
            pd = _polydata(np.vstack(pts), np.vstack(tris))
        self.actors["chosen"].GetMapper().SetInputData(pd)
        self.render()

    def piece_at(self, x, y):
        if not self.pieces:
            return None
        self.list_picker.InitializePickList()
        self.list_picker.AddPickList(self.actors["pieces"])
        if not self.list_picker.Pick(x, y, 0, self.ren):
            return None
        cid = self.list_picker.GetCellId()
        arr = self.actors["pieces"].GetMapper().GetInput().GetCellData().GetArray("piece")
        return int(arr.GetValue(cid)) if cid >= 0 and arr is not None else None

    def section_point(self, x, y):
        """Where the view ray through (x, y) meets the section plane (m), or None."""
        o, n = self.section_plane()
        pts = []
        for z in (0.0, 1.0):
            self.ren.SetDisplayPoint(x, y, z)
            self.ren.DisplayToWorld()
            w = self.ren.GetWorldPoint()
            pts.append(np.array(w[:3]) / w[3])
        d = pts[1] - pts[0]
        if abs(d @ n) < 1e-12:
            return None
        t = ((o - pts[0]) @ n) / (d @ n)
        return (pts[0] + t * d) * 1e-3

    def click_display_of(self, xyz_mm):
        return self.world_to_display(xyz_mm)

    # ---- overlays (definition) ------------------------------------------------------------------
    ROLE_COLOURS = {"driver": (1.0, 0.55, 0.0), "mouth": (0.78, 0.25, 0.78), "port end": (0.0, 0.72, 0.85),
                    "throat": (0.15, 0.7, 0.25), "interface": (0.95, 0.85, 0.2), "termination": (0.55, 0.45, 0.95),
                    "cap": (0.90, 0.20, 0.20)}                  # a cap: red, see-through (VM 02.11.26)
    # see-through where something behind matters (VM 11.11 R20 / L3): interfaces, port ends, throats 0.38, the tool's
    # preview and port end marks 0.4; drivers and mouths 0.7 (were 0.75 / 0.85 / 0.9)
    ROLE_OPACITY = {"cap": 0.35, "interface": 0.38, "port end": 0.38, "throat": 0.38, "termination": 0.38,
                    "driver": 0.7, "mouth": 0.7}
    PREVIEW_OPACITY = 0.4
    MARK_OPACITY = 0.4


    def show_marks(self, items, opacity=0.9):
        """Surfaces in their own colours (a port's End A green, End B orange): [(mesh, (r, g, b))]; [] clears."""
        for a in self.actors.pop("marks", []):
            self.ren.RemoveActor(a)
        out = []
        for mesh, col in items or []:
            if mesh is None or self.doc is None:
                continue
            a = self._actor(_polydata(mesh["points"] * 1e3, mesh["triangles"]), col)
            a.GetProperty().SetOpacity(opacity)
            a.SetPickable(False)                          # marks sit on the faces; picks go through to the model
            a.GetMapper().SetResolveCoincidentTopologyToPolygonOffset()
            a.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(-3, -3)
            self._clip(a)
            self.ren.AddActor(a)
            out.append(a)
        self.actors["marks"] = out
        self.render()

    def show_driver_glyphs(self, items):
        """Preview of drivers being made: an arrow out of each front (the radiation direction) and the motor proxy
        behind it, drawn through the cabinet (top layer) so the front side reads in the view before Create.
        items: [dict(centre m, front unit vector, size m, motor (diameter, length, offset) mm or None, colour)]; []
        clears. Every arrow has the same length, set by the largest driver (VM5: arrows cut short by the wall in front
        read as different drivers; the driver dialog warns about the wall)."""
        from vtkmodules.vtkFiltersSources import vtkArrowSource
        for a in self.actors.pop("glyphs", []):
            self.ren_top.RemoveActor(a)
        out, self._glyph_motors = [], []
        L = max([40.0] + [0.9 * float(it.get("size", 0.1)) * 1e3 for it in items or []])
        for it in items or []:
            if self.doc is None:
                break
            c = np.asarray(it["centre"], float) * 1e3
            n = np.asarray(it["front"], float)
            n = n / (np.linalg.norm(n) or 1.0)
            src = vtkArrowSource()
            src.SetTipResolution(20)
            src.SetShaftResolution(12)
            src.SetShaftRadius(0.05)
            src.SetTipRadius(0.14)
            a = self._actor(_placed(src, c, n, (L, L, L), np.array([1.0, 0.0, 0.0])), it.get("colour", (1.0, 0.55, 0.0)))
            out.append(a)
            mo = it.get("motor")
            if mo and mo[0] > 0 and mo[1] > 0:
                cyl = vtkCylinderSource()
                cyl.SetResolution(36)
                cyl.SetRadius(mo[0] / 2)
                cyl.SetHeight(mo[1])
                a = self._actor(_placed(cyl, c - n * (mo[2] + mo[1] / 2), -n, (1, 1, 1), np.array([0.0, 1.0, 0.0])),
                                (0.33, 0.35, 0.40))
                a.GetProperty().SetOpacity(0.55)
                self._clip(a)                            # B-236: cut by the section as the built proxy is (a motor in
                self._glyph_motors.append(a)             # the cut-away half floated over the cut, TH2 image 04)
                out.append(a)
        for a in out:                                    # drawn on top. The arrow is never cut, the motor is (B-236)
            self.ren_top.AddActor(a)
        self.actors["glyphs"] = out
        self.render()

    def show_preview(self, mesh):
        a = self.actors.get("preview")
        if a is None:
            if self.doc is None:
                return
            a = self._actor(vtkPolyData(), (1.0, 1.0, 1.0))
            a.GetProperty().SetOpacity(self.PREVIEW_OPACITY)
            a.GetMapper().SetResolveCoincidentTopologyToPolygonOffset()
            a.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(-3, -3)
            self.actors["preview"] = a
            self.ren.AddActor(a)
        pd = vtkPolyData() if mesh is None else _polydata(mesh["points"] * 1e3, mesh["triangles"])
        a.GetMapper().SetInputData(pd)
        self._clip(a)
        self.render()

    def _plane_source(self, ax, value_mm, res=12):
        """A square of the plane on axis `ax` at `value_mm`, round the model (twice its size each way)."""
        b = self.doc.bbox * 1e3
        size = np.linalg.norm(b[3:] - b[:3])
        others = [i for i in range(3) if i != ax]
        c = (b[:3] + b[3:]) / 2
        c[ax] = value_mm
        ps = vtkPlaneSource()
        ps.SetXResolution(res)
        ps.SetYResolution(res)
        o, p1, p2 = c.copy(), c.copy(), c.copy()
        o[others[0]] -= size
        o[others[1]] -= size
        p1[others[0]] += size
        p1[others[1]] -= size
        p2[others[0]] -= size
        p2[others[1]] += size
        ps.SetOrigin(*o)
        ps.SetPoint1(*p1)
        ps.SetPoint2(*p2)
        ps.Update()
        return ps

    def show_plane_preview(self, planes):
        """The planes of the Environment dialog while it is open: [(axis, value m)], filled faintly with a grid;
        [] clears."""
        for a in self.actors.pop("env_preview", []):
            self.ren.RemoveActor(a)
        out = []
        if self.doc is not None:
            for ax, val in planes or []:
                ps = self._plane_source(int(ax), float(val) * 1e3)
                for wire in (False, True):
                    a = self._actor(ps.GetOutput(), (0.30, 0.62, 0.95) if not wire else (0.55, 0.78, 1.0))
                    pr = a.GetProperty()
                    if wire:
                        pr.SetRepresentationToWireframe()
                        pr.SetOpacity(0.7)
                    else:
                        pr.SetOpacity(0.28)
                        pr.SetAmbient(1.0)
                        pr.SetDiffuse(0.0)
                    a.SetUseBounds(False)
                    a.SetPickable(False)
                    out.append(a)
                    self.ren.AddActor(a)
        self.actors["env_preview"] = out
        self.render()

    def set_overlays(self, build, definition):
        """Surfaces (coloured by role), motor proxies, floors and ears from the latest build."""
        for a in self.overlay_actors:
            self.ren.RemoveActor(a)
        self.overlay_actors, self.overlay_bore, self.overlay_named = [], [], {}
        try:
            self.iso_face = iso_reference(build, definition, None if self.doc is None else
                                          (self.doc.bbox[:3] + self.doc.bbox[3:]) / 2)
        except (KeyError, TypeError, ValueError):         # an incomplete build: the standard iso
            self.iso_face = None
        if build is None or self.doc is None:
            self.render()
            return
        for name, c in build.surfaces.items():
            if "mesh" not in c:
                continue
            a = self._actor(_polydata(c["mesh"]["points"] * 1e3, c["mesh"]["triangles"]),
                            self.ROLE_COLOURS.get(c["role"], (0.95, 0.85, 0.2)))
            a.GetProperty().SetOpacity(self.ROLE_OPACITY.get(c["role"], 0.7))
            self.overlay_named[name] = a
            if c["role"] == "port end":                  # across a port's bore: see-through in the paths view,
                self.overlay_bore.append(a)              # the line in the bore shows (the user, 9.12)
            a.GetMapper().SetResolveCoincidentTopologyToPolygonOffset()
            a.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(-2, -2)
            self.overlay_actors.append(a)
        self.motor_actors = {}
        for dname, d in build.drivers.items():
            mo = d.get("motor")
            if not mo:
                continue
            cyl = vtkCylinderSource()
            cyl.SetResolution(48)
            cyl.SetRadius(mo["radius"] * 1e3)
            cyl.SetHeight(mo["length"] * 1e3)
            axis = np.asarray(mo["axis"], float)
            centre = (np.asarray(mo["start"]) + axis * mo["length"] / 2) * 1e3
            t = vtkTransform()
            t.Translate(*centre)
            yhat = np.array([0.0, 1.0, 0.0])                     # vtkCylinderSource is along +y
            rot = np.cross(yhat, axis)
            ang = np.degrees(np.arccos(np.clip(yhat @ axis, -1, 1)))
            if np.linalg.norm(rot) > 1e-9:
                t.RotateWXYZ(ang, *rot)
            elif ang > 90:
                t.RotateWXYZ(180, 1, 0, 0)
            tf = vtkTransformFilter()
            tf.SetTransform(t)
            tf.SetInputConnection(cyl.GetOutputPort())
            tf.Update()
            ma = self._actor(tf.GetOutput(), (0.33, 0.35, 0.40))
            ma.SetVisibility(dname not in getattr(self, "motors_hidden", set()))
            self.motor_actors[dname] = ma
            self.overlay_actors.append(ma)
        n_clip = len(self.overlay_actors)                       # surfaces and motors follow the section plane
        b = self.doc.bbox * 1e3
        size = np.linalg.norm(b[3:] - b[:3])
        for fl in build.floors:
            ps = self._plane_source(fl["axis"], fl["value"] * 1e3)
            a = self._actor(ps.GetOutput(), (0.42, 0.44, 0.49))
            a.GetProperty().SetRepresentationToWireframe()
            a.GetProperty().SetOpacity(0.45)
            a.SetUseBounds(False)                                # see _clip_range
            self.overlay_actors.append(a)
        ears = dict(build.ears)
        dflt = getattr(self, "default_ear", None)
        if not ears and dflt is not None:                # the default ear (no ear defined): drawn too, paler (B-041)
            ears = {None: dflt}
        for name, pt in ears.items():
            sp = vtkSphereSource()
            sp.SetRadius(size * 0.012)
            sp.SetThetaResolution(24)
            sp.SetPhiResolution(16)
            sp.SetCenter(*(np.asarray(pt) * 1e3))
            sp.Update()
            a = self._actor(sp.GetOutput(), (0.30, 0.85, 0.95))
            if name is None:
                a.GetProperty().SetOpacity(0.45)
                a.SetUseBounds(False)                    # framing stays on the model
            self.overlay_actors.append(a)
        self.overlay_clip = self.overlay_actors[:n_clip]
        self.overlay_dim = [(a, a.GetProperty().GetOpacity()) for a in self.overlay_clip]
        self._dim_overlays()
        for a in self.overlay_actors:
            self.ren.AddActor(a)
        self._apply_section()
        self.render()

    def hide_motors(self, names=()):
        """The built motor proxies of these drivers hidden (their dialog previews the new one: one proxy, V4)."""
        self.motors_hidden = set(names)
        for n, a in getattr(self, "motor_actors", {}).items():
            a.SetVisibility(n not in self.motors_hidden)
        self.render()

    def _dim_overlays(self):
        """Paths in wireframe: the surfaces and motor proxies faint (the lines in front). Paths in a shaded mode: the
        overlays as defined and the opening discs hidden (P6). The port ends keep their own see-through opacity in
        both: the line in the bore shows through them, and they stay drawn (the user, 9.12: hidden where a line ran
        through them before, B-370). As defined otherwise."""
        on = self.paths_on and bool(self.path_actors)
        solid = on and self.mode != "wireframe"
        ends = {id(a) for a in getattr(self, "overlay_bore", [])}
        for a, op in getattr(self, "overlay_dim", []):
            a.GetProperty().SetOpacity(op * 0.15 if on and not solid and id(a) not in ends else op)
        for a in getattr(self, "path_discs", []):
            a.SetVisibility(not solid)

    # ---- air paths (Check paths) ----------------------------------------------------------
    CUBE_PTS = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z], float)

    def walls_locator(self):
        """A cell locator on the model's closed surface (mm), built once per model."""
        if getattr(self, "_walls", None) is None:       # (vtkOBBTree's line test finds no hits in VTK 9.7)
            from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator
            self._walls = vtkStaticCellLocator()
            self._walls.SetDataSet(self.closed)
            self._walls.BuildLocator()
        return self._walls

    def set_air_plates(self, build, plates=()):
        """The brace plates the definition fills with air (mode ignore or loss), and the thin plates across a mouth
        the path lines take as air (plates: boxes m, path_network.mouth_plates): the path lines pass through them, so
        they are no walls for the drawn lines (B-168: TLBOX1's two ignored braces made the drawn line weave through
        their openings; B-354, B-373: TH18's line through its mouth brace was pushed round the plate's rounded ends,
        a knot). Their faces: every face of the model inside a plate's box."""
        boxes = []
        for br in (getattr(build, "braces", None) or {}).values():
            if br.get("mode", "keep") != "keep" and br.get("bbox") is not None:
                bb = np.asarray(br["bbox"], float) * 1e3     # (one face's box: the plate lies a thickness behind it,
                pad = 1.0 + float(br.get("thickness", 0)) * 1e3   # its rounded ends beyond the face, B-351)
                boxes.append(np.r_[bb[:3] - pad, bb[3:] + pad])
        for bb in plates or ():
            bb = np.asarray(bb, float) * 1e3
            boxes.append(np.r_[bb[:3] - 2.0, bb[3:] + 2.0])
        faces = set()
        if boxes and self.doc is not None:
            d = self.doc.display
            P, T, F = d["points"] * 1e3, np.asarray(d["triangles"]), np.asarray(d["face"])
            for t in np.unique(F):
                X = P[T[F == t].ravel()]
                if any(np.all(X >= b[:3]) and np.all(X <= b[3:]) for b in boxes):
                    faces.add(int(t))
        self.air_boxes, self.air_faces = boxes, frozenset(faces)

    def path_walls(self):
        """The cell locator of the walls a drawn path line keeps off (mm): the model's surface without the faces of
        the plates filled with air (set_air_plates)."""
        ex = getattr(self, "air_faces", frozenset())
        if not ex:
            return self.walls_locator()
        cached = getattr(self, "_walls_air", None)
        if cached is not None and cached[0] == ex:
            return cached[1]
        from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator
        F = vtk_to_numpy(self.closed.GetCellData().GetArray("face"))
        C = vtk_to_numpy(self.closed.GetPolys().GetConnectivityArray()).reshape(-1, 3)
        pd = _polydata(vtk_to_numpy(self.closed.GetPoints().GetData()), C[~np.isin(F, list(ex))])
        loc = vtkStaticCellLocator()
        loc.SetDataSet(pd)
        loc.BuildLocator()
        self._walls_air = (ex, loc, pd)
        return loc

    def set_air_walls(self, build):
        """The walls of the closed air (mm) a drawn line is centred in (B-186): the boundary of the build's inside air
        spaces, with every driver and passive radiator and the kept braces in it. The motor proxies are left out: the
        lines are the middle path of the cabinet's air, the same for any driver (B-372). The faces between
        two inside spaces that are no driver (interfaces, port ends) are left out: the air goes on there. Two
        locators: the walls a point climbs away from (the mouth left out: open, a line keeps its place along it), and
        the walls a move may not cross (the mouth in: 6x6.5's points climbed 793 mm out through it). None when the
        build has no meshes of its spaces: the model's surface then."""
        regs = [r for r in (getattr(build, "regions", None) or []) if not r.get("exterior")]
        key = (id(build), tuple(r.get("name") for r in regs))
        if getattr(self, "_air_walls", None) is not None and self._air_walls[0] == key:
            return
        self._air_walls = (key, None, None)
        tris, count = [], {}
        for r in regs:
            m = r.get("mesh_closed") or r.get("mesh")
            if not m or not len(m.get("triangles", [])):
                continue
            X = np.asarray(m["points"], float)[np.asarray(m["triangles"], int)] * 1e3
            tris.append(X)
            for k in map(tuple, np.round(X.mean(axis=1), 3)):
                count[k] = count.get(k, 0) + 1
        if not tris:
            return
        X = np.vstack(tris)
        X = X[np.array([count[k] == 1 for k in map(tuple, np.round(X.mean(axis=1), 3))], bool)]
        X = X[~_on_motors(X, build)]                     # the lines ignore the motor proxies (B-372)
        drv, mouth = [], set()
        for s in (getattr(build, "surfaces", None) or {}).values():   # the drivers: walls between their two spaces
            if s.get("mesh") is None:
                continue
            Y = np.asarray(s["mesh"]["points"], float)[np.asarray(s["mesh"]["triangles"], int)] * 1e3
            if s.get("role") == "driver":
                drv.append(Y)
            elif s.get("role") == "mouth":
                mouth |= set(map(tuple, np.round(Y.mean(axis=1), 3)))
        X = np.vstack([X] + drv)
        if not len(X):
            return
        open_ = np.array([k in mouth for k in map(tuple, np.round(X.mean(axis=1), 3))], bool)
        from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator

        def locator(Y):
            pd = _polydata(Y.reshape(-1, 3), np.arange(len(Y) * 3).reshape(-1, 3))
            loc = vtkStaticCellLocator()
            loc.SetDataSet(pd)
            loc.BuildLocator()
            return loc
        self._air_walls = (key, locator(X[~open_]) if np.any(~open_) else None, locator(X))
        self._centred_lines = {}

    def centre_walls(self, cross: bool = False):
        """The walls the centring keeps off (mm): the closed air's (set_air_walls) without the mouth, or with it for
        the moves' crossing test (cross); else the model's surface."""
        aw = getattr(self, "_air_walls", None)
        if aw is not None and aw[1] is not None:
            return aw[2] if cross else aw[1]
        return self.path_walls()

    def _in_path_solid(self, X) -> np.ndarray:
        """Points (mm) inside the solid, a plate filled with air counted as air."""
        X = np.asarray(X, float)
        out = self._in_solid(X)
        for b in getattr(self, "air_boxes", []) or []:
            out &= ~(np.all(X >= b[:3], axis=1) & np.all(X <= b[3:], axis=1))
        return out

    CENTRE_SAMPLES = 200                                # points of a drawn line centred in its passage (at most)
    CENTRE_PASSES = 2

    def centred(self, pts, r, closed_start=False, keep_axis=None, planes=(), held=None):
        """A drawn path line (mm) moved to the middle of its passage (B-168, VM 21.11: FINAL's line went to the
        corner at its fold, TLBOX1's started in the corner of its closed end). Only the drawn line moves, the
        engine's lines stay as they are. Each point climbs the distance from the walls in the plane across the
        line until it is no farther from them anywhere near: the ridge of the passage, the middle between the
        walls of a channel and of a fold's inner and outer corner. Only a point nearer a wall than to that middle
        moves (fully below 45 % of the way, not above 75 %): a line through a wide space stays as the engine has
        it. The last point stays (the surface or the line it ends on). The first point stays too, unless the line
        starts at a closed end: it then takes the offset of the line one passage width in, the middle of the end
        wall. The moves are smoothed along the line over half the passage's half width. keep_axis:
        a 2.5D design's extrusion axis, the lines stay in its middle layer and move in the layer only. planes: the
        design's mirror planes [(axis, value mm, tolerance mm)]: a point on one moves in it only, the middle of a
        symmetric passage is on its plane (B-237: TH2's line climbed 80 mm off z = 305 mm away from the spine
        plates the engine's line passes). held: per point, the share of its place the engine keeps (1: a point on
        the flow centre, path_network.flow_centred, stays where it is; the user 7.12: the line on the flow centre, not
        moved back to the middle of the widest air)."""
        pts = np.asarray(pts, float)
        if self.doc is None or getattr(self, "closed", None) is None or len(pts) < 3 or not r > 0:
            return pts.copy()
        cache = self.__dict__.setdefault("_centred_lines", {})
        planes = tuple((int(a), float(v), float(t)) for a, v, t in (planes or ()))
        hw = None
        if held is not None and len(held) == len(pts):
            hw = np.clip(np.asarray(held, float), 0.0, 1.0)
        key = (pts.tobytes(), round(float(r), 6), bool(closed_start), getattr(self, "air_faces", frozenset()),
               keep_axis, planes, None if hw is None else hw.tobytes())
        if key in cache:
            return cache[key].copy()
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        L = float(arc[-1])
        if L < 4 * r:
            return pts.copy()
        n = int(np.clip(np.ceil(L / r), 8, self.CENTRE_SAMPLES)) + 1
        s = np.linspace(0.0, L, n)
        Q = np.column_stack([np.interp(s, arc, pts[:, j]) for j in range(3)])
        free_ = 1.0 - (np.interp(s, arc, hw) if hw is not None else np.zeros(len(s)))   # (a flow-centre point stays)
        pinned = [(a, np.abs(Q[:, a] - v) <= t) for a, v, t in planes]   # the points on a mirror plane
        loc = self.centre_walls()
        from vtkmodules.vtkCommonCore import reference
        q_, cid, sid, d2 = [0.0, 0.0, 0.0], reference(0), reference(0), reference(0.0)

        def dist(x, lc=loc):
            lc.FindClosestPoint(x, q_, cid, sid, d2)
            return float(np.sqrt(float(d2)))
        lx = self.centre_walls(cross=True)               # a point nearer the mouth than any wall keeps its place:
        at_mouth = np.zeros(len(Q), bool)                # the line runs along the opening (B-186)
        if lx is not loc:
            at_mouth = np.array([dist(x, lx) < 0.9 * dist(x) for x in Q], bool)
        ds = L / (n - 1)
        kt = max(1, int(round(2.0 * r / ds)))            # the tangent over about two tube radii each way
        ang = np.linspace(0.0, 2 * np.pi, 7)[:-1]
        inside = self._in_path_solid(Q)
        D = np.zeros_like(Q)
        d0 = [None] * n                                  # each point's distance from the walls where the engine has it
        for _ in range(self.CENTRE_PASSES):
            X = Q + D
            T = X[np.minimum(np.arange(n) + kt, n - 1)] - X[np.maximum(np.arange(n) - kt, 0)]
            T /= np.maximum(np.linalg.norm(T, axis=1), 1e-12)[:, None]
            dd = np.zeros(n)
            for i in range(n - 1):
                if inside[i]:
                    continue
                t = T[i]
                u = np.cross(t, np.eye(3)[int(np.argmin(np.abs(t)))])
                u /= max(np.linalg.norm(u), 1e-12)
                v = np.cross(t, u)
                dirs = [np.cos(a_) * u + np.sin(a_) * v for a_ in ang]
                for k_ax in [keep_axis] + [a for a, on in pinned if on[i]]:   # in the layer only, in the plane
                    if k_ax is None:
                        continue
                    dirs = [q for q in (np.where(np.arange(3) == int(k_ax), 0.0, e) for e in dirs)
                            if np.linalg.norm(q) > 0.3]
                    dirs = [q / np.linalg.norm(q) for q in dirs]
                x = X[i].copy()
                dx = dist(x)
                step = max(0.5 * dx, 0.25 * r)
                for _k in range(6 if dirs else 0):
                    best = None
                    for e in dirs:
                        y = x + step * e
                        dy = dist(y)
                        if dy > dx * 1.03 + 0.3 and (best is None or dy > best[0]):   # (across a wide passage
                            #                       the distance is flat: the point stays, the 2.5D middle layer kept)
                            best = (dy, y)
                    if best is None:
                        step *= 0.5
                    else:
                        dx, x = best
                if d0[i] is None:
                    d0[i] = dist(Q[i])
                w_ = float(np.clip((0.75 - d0[i] / max(dx, 1e-9)) / 0.3, 0.0, 1.0))   # only a line nearer a wall
                D[i] = 0.0 if at_mouth[i] else w_ * (x - Q[i])   # than to the middle moves: a wide space's line stays
                dd[i] = dx
            if closed_start:                             # the start: the offset one passage width in
                kc = next((k for k in range(1, n - 1) if s[k] >= 1.2 * max(dd[k], r)), None)
                if kc is not None:
                    t0 = T[0]
                    off = D[kc] - (D[kc] @ t0) * t0
                    D[:kc] = off
            else:
                D[0] = 0.0
            D[-1] = 0.0
            half = float(np.median(dd[dd > 0])) if np.any(dd > 0) else r
            m_ = int(np.clip(2 * (0.5 * half / ds) ** 2, kt, 300))   # a Gaussian over half the passage's half width
            for _k in range(m_):                         # smoothed along the line: no kink where a point moved
                D[1:-1] = 0.25 * D[:-2] + 0.5 * D[1:-1] + 0.25 * D[2:]
                if not closed_start:
                    D[0] = 0.0
        if keep_axis is not None:                        # a 2.5D design: its lines stay in the middle layer
            D[:, int(keep_axis)] = 0.0
        for a, on in pinned:                             # a symmetric passage's line: on its plane
            D[on, a] = 0.0
        D *= free_[:, None]
        D = self._moves_in_air(Q, D, dist, r, keep_axis, pinned)
        moved = Q + D
        bad = self._in_path_solid(moved)                 # a move that ends in the solid is not taken
        D[bad] = 0.0
        out = pts + np.column_stack([np.interp(arc, s, D[:, j]) for j in range(3)])
        lxc = self.centre_walls(cross=True)              # each point's move within CENTRE_REACH half widths where it
        for j in np.flatnonzero(np.linalg.norm(out - pts, axis=1) > 1e-6):   # ends (B-186), also between samples:
            mv = out[j] - pts[j]                         # the interpolated move beside a flow-centre stretch
            Lm = float(np.linalg.norm(mv))

            def fits(t, j=j, mv=mv, Lm=Lm):
                return t * Lm <= self.CENTRE_REACH * dist(pts[j] + t * mv, lxc) + 2.0
            if fits(1.0):
                continue
            lo_, hi_ = 0.0, 1.0
            for _k in range(10):
                mid = 0.5 * (lo_ + hi_)
                lo_, hi_ = (mid, hi_) if fits(mid) else (lo_, mid)
            out[j] = pts[j] + lo_ * mv
        if pinned:                                       # a line point between two samples whose move crosses a wall
            lx_, hit_ = self.centre_walls(cross=True), vtkPoints()   # (TH2: into a spine plate at a window's
            for j in np.flatnonzero(np.linalg.norm(out - pts, axis=1) > 1e-6):   # edge) stays where it is
                hit_.Reset()
                lx_.IntersectWithLine(pts[j], out[j], 1e-9, hit_, None)
                if hit_.GetNumberOfPoints():
                    out[j] = pts[j]
        if len(cache) > 400:
            cache.clear()
        cache[key] = out
        return out.copy()

    CENTRE_REACH = 1.5                                  # a centring move: at most this many times the passage's
    #                                                     half width where it ends (a corner's point to the middle)

    def _moves_in_air(self, Q, D, dist, r, keep_axis=None, pinned=()):
        """The centring moves D of the points Q (mm) cut back so that each stays in the closed air (B-186): the way from
        the engine's point to the drawn one crosses no wall of the air (centre_walls: the mouth, a driver) and is no
        longer than CENTRE_REACH half widths of the passage where it ends. A cut move is smoothed with
        its neighbours again and checked once more; what still fails stays where the engine has it."""
        D = np.array(D, float)
        loc = self.centre_walls(cross=True)
        hit = vtkPoints()

        def crossing(a, b):                              # the share of the way a -> b before its first wall, or 1
            hit.Reset()
            loc.IntersectWithLine(a, b, 1e-9, hit, None)
            L = float(np.linalg.norm(b - a))
            if not hit.GetNumberOfPoints() or L <= 0:
                return 1.0
            t = min(float(np.linalg.norm(np.asarray(hit.GetPoint(i)) - a)) for i in range(hit.GetNumberOfPoints())) / L
            return max(0.0, t - min(0.5, 0.5 * r / L))  # (half a tube radius off the wall)

        def cut(D):
            n_cut = 0
            for i in np.flatnonzero(np.linalg.norm(D, axis=1) > 1e-6):
                L = float(np.linalg.norm(D[i]))
                t = crossing(Q[i], Q[i] + D[i])
                reach = self.CENTRE_REACH * max(dist(Q[i] + t * D[i]), 0.0)
                if t * L > reach:
                    t = reach / L
                if t < 1.0:
                    D[i] *= t
                    n_cut += 1
            return n_cut
        if not cut(D):
            return D
        for _ in range(2):                               # smoothed again: no kink where a move was cut
            for _k in range(4):
                D[1:-1] = 0.25 * D[:-2] + 0.5 * D[1:-1] + 0.25 * D[2:]
            if keep_axis is not None:
                D[:, int(keep_axis)] = 0.0
            for a, on in pinned:
                D[on, a] = 0.0
            if not cut(D):
                break
        return D

    def as_drawn(self, pts, tol: float = 3.0):
        """Points of the engine's path lines (mm) moved as the drawn lines were (centred): each by the move of the
        nearest point on a line, when the line passes within tol mm (the field's tubes along the lines, B-168). The
        move is interpolated along each segment (B-346: taken at the vertices only, 8 mm apart, a tube point between
        two got none and the tube turned into a comb)."""
        pts = np.asarray(pts, float)
        pairs = getattr(self, "drawn_shift", None) or []
        if not pairs or not len(pts):
            return pts
        key = (id(pairs), len(pairs))                    # (draw_paths starts a new list: a new tree)
        c = getattr(self, "_shift_tree", None)
        if c is None or c[0] != key:
            from scipy.spatial import cKDTree
            A, B = [], []
            for p0, p1 in pairs:
                a, b = _along_pair(p0, p1)
                A.append(a)
                B.append(b - a)
            c = self._shift_tree = (key, cKDTree(np.vstack(A)), np.vstack(B))
        d, k = c[1].query(pts)
        return pts + np.where((d <= tol)[:, None], c[2][k], 0.0)

    TUBE_GAP = 1.05                                      # a drawn line point keeps this many tube radii off a wall
    TUBE_MIN = 0.15                                      # a tube thinned in a passage narrower than it: not below
                                                         # this share of its radius

    def tube_in_air(self, pts, r, resample=True):
        """(points, radius per point) of a path tube of radius r (mm) that stays in the air at one thickness (B-133;
        B-110: a smoothed line cuts a fold's corner close to the wall's tip). Only the drawn line moves, the engine's
        path lines stay as they are. The line is resampled every quarter radius. A point nearer a wall than the
        radius is pushed away from its nearest wall point towards the passage's middle, never past it (a ray to the
        opposite wall), and its neighbours follow smoothly so the line bends, not kinks. Repeated until every point
        has the room. Only where the passage is narrower than the tube is the radius cut to the room there."""
        pts = np.array(pts, float)                       # (a copy: the caller's line is never changed)
        rad = np.full(len(pts), float(r))
        if self.doc is None or getattr(self, "closed", None) is None or not r > 0 or len(pts) < 2:
            return pts, rad
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        if arc[-1] <= 0:
            return pts, rad
        n = int(min(max(len(pts), np.ceil(arc[-1] / (0.25 * r)) + 1), 8000))
        if resample and n > len(pts):                    # (the field's tubes keep their points: one value each)
            s_ = np.unique(np.r_[np.linspace(0.0, arc[-1], n), arc])
            pts = np.column_stack([np.interp(s_, arc, pts[:, j]) for j in range(3)])
        loc = self.path_walls()
        from vtkmodules.vtkCommonCore import reference
        q, cid, sid, d2 = [0.0, 0.0, 0.0], reference(0), reference(0), reference(0.0)
        hit = vtkPoints()

        def nearest(X):
            out, d = np.empty((len(X), 3)), np.empty(len(X))
            for i, x in enumerate(X):
                loc.FindClosestPoint(x, q, cid, sid, d2)
                out[i], d[i] = q, np.sqrt(float(d2))
            return out, d

        def room(a, u, far):                             # distance from a along u to the first wall, else far
            hit.Reset()
            loc.IntersectWithLine(a, a + u * far, 1e-9, hit, None)
            k = hit.GetNumberOfPoints()
            return min([far] + [float(np.linalg.norm(np.asarray(hit.GetPoint(i)) - a)) for i in range(k)])
        want = self.TUBE_GAP * r
        Q, dist = nearest(pts)
        act = np.flatnonzero(dist < 3.0 * want)          # the points a push or a neighbour's can bring to a wall
        if len(act):
            step = arc[-1] / max(len(pts) - 1, 1)
            hw = int(min(max(round(1.5 * r / max(step, 1e-9)), 0), 40))   # neighbours that follow a push
            ker = np.r_[np.arange(1, hw + 2), np.arange(hw, 0, -1)].astype(float)
            ker /= ker.max()
            for _ in range(12):
                bad = act[dist[act] < want * 0.999]
                if not len(bad):
                    break
                inside = self._in_path_solid(pts[bad])
                v = pts[bad] - Q[bad]
                ln = np.linalg.norm(v, axis=1)
                ok = ln > 1e-9
                u = np.where(ok[:, None], v / np.where(ok, ln, 1.0)[:, None], 0.0)
                u[inside] = -u[inside]                   # in the solid: through the nearest wall, into the air
                disp = np.zeros_like(pts)
                for j, i in enumerate(bad):
                    if not ok[j]:
                        continue
                    a = Q[i] + u[j] * (1e-3 * r)         # the room across the passage from the wall point
                    across = room(a, u[j], 2.0 * want)
                    disp[i] = Q[i] + u[j] * min(want, 0.5 * across) - pts[i]
                if not np.any(disp):
                    break
                if hw:                                   # the neighbours follow, the pushed points keep theirs
                    big = np.zeros(len(pts))
                    sm = np.zeros_like(pts)
                    for i in bad:
                        lo, hi = max(i - hw, 0), min(i + hw + 1, len(pts))
                        w_ = ker[lo - i + hw:hi - i + hw]
                        mag = float(np.linalg.norm(disp[i]))
                        take = w_ * mag > big[lo:hi]
                        sm[lo:hi][take] = w_[take, None] * disp[i]
                        big[lo:hi][take] = (w_ * mag)[take]
                    sm[bad] = disp[bad]
                    disp = sm
                moved = np.flatnonzero(np.any(disp != 0.0, axis=1))
                trial = pts.copy()
                trial[moved] += disp[moved]
                ins = self._in_path_solid(trial[moved])  # a neighbour's move never puts it in the solid
                moved = moved[~ins]
                pts[moved] = trial[moved]
                Q[moved], dist[moved] = nearest(pts[moved])
                act = np.union1d(act, moved)
        rad = np.where(dist >= want * 0.999, float(r), np.clip(dist / self.TUBE_GAP, self.TUBE_MIN * r, r))
        return pts, rad

    def _in_solid(self, X) -> np.ndarray:
        """Points (mm) inside the model's solid."""
        from vtkmodules.vtkFiltersModeling import vtkSelectEnclosedPoints
        pd = _polydata(np.asarray(X, float))
        sel = vtkSelectEnclosedPoints()
        sel.SetInputData(pd)
        sel.SetSurfaceData(self.closed)
        sel.Update()
        return np.array([bool(sel.IsInside(i)) for i in range(len(X))], bool)

    def fit_closed_end(self, pts, h):
        """The closed-end square of a line starting at pts[0] (mm), half size h, inside the air (B-027: centred on the
        line's end it entered the end wall by up to half its size, 3-13 mm in FINAL, 6x6.5 and TH_box). First the
        clearance along the axes (the square is axis-aligned): moved off the walls, smaller where the channel is
        narrower; else moved along the line, smaller in steps. Accepted when no ray from its centre to its corners,
        edge and face middles crosses a wall. Returns (centre, half size); as given when no fit is found."""
        pts = np.asarray(pts, float)
        if self.doc is None or len(pts) < 2 or getattr(self, "closed", None) is None:
            return pts[0], h
        self.walls_locator()
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]

        def at(s):
            return np.array([np.interp(s, arc, pts[:, j]) for j in range(3)])
        hit = vtkPoints()

        def wall(a, b):                                  # distance from a to the first wall towards b, or None
            hit.Reset()
            self._walls.IntersectWithLine(a, b, 1e-9, hit, None)
            n = hit.GetNumberOfPoints()
            return min(np.linalg.norm(np.asarray(hit.GetPoint(i)) - a) for i in range(n)) if n else None

        def fits(c, hk):
            return all(wall(c, c + hk * q) is None for q in self.CUBE_PTS)
        ref = at(min(3.0 * h, arc[-1] * 0.5))           # a point of the line in the air, past the square
        c = pts[0]
        if wall(ref, c) is None:                         # the axes: free room each way, the square inside it
            hk, m = h, 0.03 * h                          # (a small gap: a face on a wall meets it)
            for _ in range(3):
                for ax in range(3):
                    e = np.eye(3)[ax] * 2.0 * h
                    lo, hi = wall(c, c - e), wall(c, c + e)
                    lo, hi = 2.0 * h if lo is None else lo - m, 2.0 * h if hi is None else hi - m
                    hk = min(hk, 0.5 * (lo + hi))
                    c = c.copy()
                    c[ax] += max(0.0, hk - lo) - max(0.0, hk - hi)
            while hk >= 0.35 * h and wall(ref, c) is None:   # (a step or slanted wall off the axes: smaller)
                if fits(c, hk):
                    return c, hk
                hk *= 0.85
        for k in (1.0, 0.75, 0.5, 0.35):                 # along the line, smaller in steps (slanted walls)
            hk = h * k
            for s in np.linspace(0.0, 1.5 * hk, 7):
                c = at(min(s, arc[-1] * 0.5))
                if wall(ref, c) is None and fits(c, hk):
                    return c, hk
        return pts[0], h

    def set_paths(self, paths, colours: dict, build=None, show: bool | None = None, details: bool = False,
                  compare=None, highlight=None):
        """The air paths in the view: each line's main centreline as a thin tube in its space's colour (a mirror image
        dashed), chambers as spheres, interfaces and openings as discs, driver taps, closed ends, forks that are setup
        errors (red) with every path of them, the interfaces Check paths proposes (ticked: red discs, else grey), and a
        label per space. details: the side pieces, the summed splits and the pockets too. compare: another method's
        Paths, its main centrelines dashed and thin. highlight: (space, index) of the proposal selected in the panel
        (yellow, larger). colours: space -> (r, g, b)."""
        for a in self.path_actors:
            self.ren.RemoveActor(a)
        self.path_actors, self.path_discs, self.path_tubes, self.path_lines = [], [], [], []
        self._field_parts = None
        if show is not None:
            self.paths_on = bool(show)
            self.buttons["paths"].setChecked(self.paths_on)
        self.paths_shown, self.paths_stale = (paths if self.paths_on else None), False
        if self.doc is None:
            return
        self.set_mode(self.mode, render=False)
        if not self.paths_on or paths is None:
            self._dim_overlays()
            self.render()
            if self.field_hook is not None:
                self.field_hook()                        # (hides the key and the frequency row)
            return
        from vtkmodules.vtkFiltersCore import vtkTubeFilter
        from vtkmodules.vtkFiltersSources import vtkCubeSource
        size = float(np.linalg.norm(self.doc.bbox[3:] - self.doc.bbox[:3]) * 1e3)
        labels = []
        if build is not None:                            # plates filled with air: no walls for the lines (B-168)
            self.set_air_plates(build, (getattr(paths, "network", None) or {}).get("plates") or ())
            self.set_air_walls(build)                    # the closed air the drawn lines stay in (B-186)

        def add(pd, col, opacity=1.0):
            a = self._actor(pd, col)
            a.GetProperty().SetOpacity(opacity)
            self.ren.AddActor(a)
            self.path_actors.append(a)
            return a

        def tube(pts, r, col, opacity=1.0):
            if len(pts) < 2:
                return
            pts, rad = self.tube_in_air(pts, r * self.path_scale)   # Settings > Appearance > Path line thickness
            self.path_lines.append(np.asarray(pts, float))  # (mm, as drawn)
            pd = _polydata(pts, lines=[range(len(pts))])
            arr = numpy_to_vtk(np.ascontiguousarray(rad, float), deep=True)
            arr.SetName("radius")
            pd.GetPointData().SetScalars(arr)
            tf = vtkTubeFilter()
            tf.SetInputData(pd)
            tf.SetVaryRadiusToVaryRadiusByAbsoluteScalar()   # thinner only in a passage narrower than it (B-133)
            tf.SetNumberOfSides(14)
            tf.CappingOn()
            tf.Update()
            self.path_tubes.append(add(tf.GetOutput(), col, opacity))

        def ball(c, r, col, opacity=1.0):
            sp = vtkSphereSource()
            sp.SetCenter(*c)
            sp.SetRadius(r)
            sp.SetThetaResolution(20)
            sp.SetPhiResolution(14)
            sp.Update()
            add(sp.GetOutput(), col, opacity)

        def cube(c, r, col):
            cs = vtkCubeSource()
            cs.SetCenter(*c)
            cs.SetXLength(2 * r)
            cs.SetYLength(2 * r)
            cs.SetZLength(2 * r)
            cs.Update()
            add(cs.GetOutput(), col)

        def disc(c, n, r, col, opacity=0.9):
            cyl = vtkCylinderSource()
            cyl.SetResolution(32)
            cyl.SetRadius(r)
            cyl.SetHeight(max(size * 0.002, 1.0))
            t = vtkTransform()
            t.Translate(*c)
            n = np.asarray(n, float) / max(np.linalg.norm(n), 1e-12)
            yhat = np.array([0.0, 1.0, 0.0])
            rot = np.cross(yhat, n)
            ang = np.degrees(np.arccos(np.clip(yhat @ n, -1, 1)))
            if np.linalg.norm(rot) > 1e-9:
                t.RotateWXYZ(ang, *rot)
            tf = vtkTransformFilter()
            tf.SetTransform(t)
            tf.SetInputConnection(cyl.GetOutputPort())
            tf.Update()
            add(tf.GetOutput(), col, opacity)

        def section(c, k, value, col, opacity):
            """An axis-plane cut drawn over its piece: the clip box's rectangle on the plane."""
            from vtkmodules.vtkFiltersSources import vtkPlaneSource
            lo, hi = np.asarray(c["clip"][:3], float) * 1e3, np.asarray(c["clip"][3:], float) * 1e3
            a, b = [j for j in range(3) if j != k]
            o_, p1, p2 = lo.copy(), lo.copy(), lo.copy()
            for q in (o_, p1, p2):
                q[k] = value * 1e3
            p1[a], p2[b] = hi[a], hi[b]
            ps = vtkPlaneSource()
            ps.SetOrigin(*o_)
            ps.SetPoint1(*p1)
            ps.SetPoint2(*p2)
            ps.Update()
            add(ps.GetOutput(), col, opacity)

        def dashed(pts, step):
            pts = np.asarray(pts, float)
            s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
            out, t0 = [], 0.0
            while t0 < s_[-1]:
                t1 = min(t0 + step, s_[-1])
                tt = np.linspace(t0, t1, 4)
                out.append(np.column_stack([np.interp(tt, s_, pts[:, i]) for i in range(3)]))
                t0 += 2 * step
            return out
        net = getattr(paths, "network", None)
        net_pts = None
        self.drawn_shift = []                            # (line mm, as drawn mm): the field's tubes follow (B-168)
        self._shift_tree = None
        self.net_drawn = []                              # per network line as drawn: dict(colours, dashed, cube)
        self.own_lines = {}                              # space -> its own line as drawn (mm): a space off the network
        self.own_dashed = set()                          # the spaces drawn dashed: the second of a mirror pair
        self.stub_drawn = []                             # (space, a closed stub beyond an opening as drawn, mm)
        if net and net.get("lines"):                     # the path network: one colour per line, mirror images
            rn = size * 0.0045                           # dotted; closed ends (squares), joins (white), driver taps
            lines_ = net["lines"]                        # (red), the mouth (gold)
            lc = network_colours(lines_)
            pcs = net_pieces(paths, build) if build is not None else None
            self.net_pieces = pcs
            lcol = net_line_colours(net)                 # one colour per acoustic line, through its junctions
            g_ = float(net.get("g") or 0.0) * 1e3        # the mirror planes a line on them keeps to (mm)
            mplanes = [(int(a), float(v) * 1e3, max(1.0 * g_, 4.0)) for a, v in (net.get("planes") or ())
                       if net.get("extruded") is None or int(a) != int(net["extruded"])]
            pal = [tuple(int(c[j:j + 2], 16) / 255 for j in (1, 3, 5)) for c in theme.PATHS]
            moved = []                                   # (the engine's points, as drawn): taps and joins follow
            for ln in lines_:                            # each line in the passage's middle (B-168)
                pts0 = np.asarray(ln["points"], float) * 1e3
                src = lines_[ln["mirror_of"]] if ln.get("dotted") and ln.get("mirror_of") is not None else ln
                moved.append((pts0, self.centred(pts0, rn * self.path_scale,
                                                 closed_start=src.get("start_kind", "closed end") == "closed end",
                                                 keep_axis=None if src.get("offplane") else net.get("extruded"),
                                                 planes=mplanes, held=ln.get("centre"))))

            def follow(q, skip=None):                    # a point on a line: moved with the line's nearest point,
                q = np.asarray(q, float) * 1e3           # the move interpolated along its segment (B-346)
                dense = [_along_pair(p0, p1) for j, (p0, p1) in enumerate(moved) if j != skip]
                best = min(((float(np.min(np.linalg.norm(a - q, axis=1))), a, b) for a, b in dense),
                           key=lambda x: x[0], default=None)
                if best is None:
                    return q
                k = int(np.argmin(np.linalg.norm(best[1] - q, axis=1)))
                return q + (best[2][k] - best[1][k])
            for i, ln in enumerate(lines_):              # a line's end on the line it joins follows that line
                if ln.get("join") is not None and len(moved[i][1]) > 1:
                    p0, p1 = moved[i]
                    shift = follow(ln["join"], skip=i) - np.asarray(ln["join"], float) * 1e3
                    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p0, axis=0), axis=1))]
                    w_ = np.clip(1.0 - (arc[-1] - arc) / max(4.0 * rn * self.path_scale, 1e-9), 0.0, 1.0)
                    moved[i] = (p0, p1 + w_[:, None] * shift)
            for i, ln in enumerate(lines_):
                col = lc[i]
                pts0, pts = moved[i]
                src = lines_[ln["mirror_of"]] if ln.get("dotted") and ln.get("mirror_of") is not None else ln
                segs = (lcol or {}).get("segments", {}).get(i)
                if segs:                                 # (the 2026-11-05 rule: a line keeps its colour where it
                    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts0, axis=0), axis=1))] / 1e3   # carries on,
                    for s0, s1, c in segs:               # a side branch takes the main line's after it joins)
                        k = (arc >= s0 - 1e-9) & (arc <= s1 + 1e-9)
                        q = np.vstack([[np.interp(s0, arc, pts[:, j]) for j in range(3)], pts[k],
                                       [np.interp(s1, arc, pts[:, j]) for j in range(3)]])
                        cc = pal[c % len(pal)]
                        if lcol["dashed"].get(i):        # a mirror image: the same colour, dashed, opaque as
                            for sg in dashed(q, size * 0.012):   # its source: lines behind it stay behind (B-329)
                                tube(sg, rn, cc)
                        else:
                            tube(q, rn, cc)
                    col = pal[segs[0][2] % len(pal)]
                    dash_ = bool(lcol["dashed"].get(i))
                else:
                    dash_ = bool(ln.get("dotted") or ln.get("arm_of") is not None)   # a mirror image or arm
                    for sg in (dashed(pts, size * 0.012) if dash_ else [pts]):
                        tube(sg, rn, col)
                cube_ = src.get("start_kind", "closed end") == "closed end"   # (a mirror arm starts as a split)
                if cube_:
                    cube(*self.fit_closed_end(pts, rn * 2.2), col)
                self.net_drawn.append(dict(colours=[c for _, _, c in segs] if segs else [], colour=col,
                                           dashed=dash_, cube=cube_))
            for ln in lines_:
                for q_ in (ln.get("join"), ln.get("split")):   # where it joins, or splits from, another line
                    if q_ is not None:
                        ball(follow(q_), rn * 2.4, (0.97, 0.97, 0.97))
            for t in net.get("taps", []):
                ball(follow(t["point"]), rn * 2.2, (0.86, 0.15, 0.15))
            for m in net.get("mouths", []):
                ball(np.asarray(m, float) * 1e3, rn * 2.8, (1.0, 0.78, 0.1))
            net_pts = np.vstack([np.asarray(ln["points"], float) for ln in lines_])
            self.drawn_shift += moved
        from ..engine.paths import mirror_partner
        drawn = []
        for s in paths.spaces.values():
            drawn.append(s.name)
            col = colours.get(s.name, (0.8, 0.8, 0.8))
            if s.kind == "chamber":
                ball(np.asarray(s.centroid) * 1e3, float(np.clip((s.volume ** (1 / 3)) * 180, size * 0.008,
                                                                 size * (0.03 if net_pts is not None else 0.05))), col,
                     0.12 if net_pts is not None else 0.55)
                if details:                              # names and lengths live in the tree and the Paths panel
                    labels.append((f"{s.name}", np.asarray(s.centroid) * 1e3, col))
            elif net_pts is not None and not details and _on_network(s, net_pts, net.get("extruded"),
                                                                     _span(build, s.name, net.get("extruded"))) \
                    and (s.kind != "port" or _net_in_air(build, s.name, net["lines"])):   # B-375: a port's own line
                # unless a network line runs in its bore (the slot box's port lies beside the front slot's line)
                r = float(np.clip(np.sqrt(s.volume / max(s.length, 1e-3) / np.pi) * 1e3 * 0.15, size * 0.003,
                                  size * 0.008))         # the network draws this space's line, a closed stub
                for st in getattr(s, "stub_lines", None) or []:   # beyond its opening dashed as before (B-290:
                    sp_ = np.asarray(st, float) * 1e3                 # Against all Odds on the network, B-359)
                    if len(sp_) > 2:
                        sp_ = self.centred(sp_, 0.7 * r * self.path_scale, closed_start=False)
                    self.stub_drawn.append((s.name, sp_))
                    for seg in dashed(sp_, size * 0.012):
                        tube(seg, 0.7 * r, col, 0.9)
                    cube(*self.fit_closed_end(sp_[::-1], 0.7 * r * 2.2), col)
            else:
                S = s.volume / max(s.length, 1e-3)
                r = float(np.clip(np.sqrt(S / np.pi) * 1e3 * 0.15, size * 0.003, size * 0.008))
                other = mirror_partner(s)
                mirror = other is not None and other in drawn      # the pair's second one dashed, the first solid
                pls = getattr(s, "view_lines", None) or s.polylines
                if not details and pls and not any(f.error for f in s.forks):   # the main path only
                    pls = [pls[min(getattr(s, "main", 0), len(pls) - 1)]]
                thin = net_pts is not None and details   # Advanced > Extraction with the network: the extraction
                ce_ = np.asarray(s.closed_end, float) * 1e3 if s.closed_end is not None else None
                for pl in pls:                           # thin and see-through under the smooth lines
                    pts = np.asarray(pl, float) * 1e3
                    if not thin and len(pts) > 2:        # in the passage's middle (B-168)
                        if ce_ is not None and np.linalg.norm(pts[-1] - ce_) < np.linalg.norm(pts[0] - ce_):
                            pts = pts[::-1]              # (from the closed end)
                        p0_ = pts
                        pts = self.centred(pts, r * self.path_scale, closed_start=ce_ is not None and
                                           float(np.linalg.norm(pts[0] - ce_)) < 3 * r)
                        self.drawn_shift.append((p0_, pts))
                    self.own_lines[s.name] = pts
                    if thin:
                        tube(pts, size * 0.0016, col, 0.5)
                    elif mirror:                         # opaque as its partner (B-329: see-through dashes
                        self.own_dashed.add(s.name)      # over Skhorn's three stacked vents showed the bottom one's
                        for seg in dashed(pts, size * 0.02):   # colour, the solid side the top one's)
                            tube(seg, r, col)
                    else:
                        tube(pts, r, col)
                for st in ([] if thin else getattr(s, "stub_lines", None) or []):   # a closed stub beyond an
                    sp_ = np.asarray(st, float) * 1e3                                 # opening: dashed, its
                    if len(sp_) > 2:                                                  # closed end a square (B-290)
                        sp_ = self.centred(sp_, 0.7 * r * self.path_scale, closed_start=False)
                    self.stub_drawn.append((s.name, sp_))
                    for seg in dashed(sp_, size * 0.012):
                        tube(seg, 0.7 * r, col, 0.9)
                    cube(*self.fit_closed_end(sp_[::-1], 0.7 * r * 2.2), col)
                if net_pts is not None:                  # a space off the network (a pocket off the middle
                    r = size * 0.0025                    # plane): thin, in its space's colour
                if s.polylines and details:
                    main = np.asarray(max(s.polylines, key=len), float) * 1e3
                    lab = f"{s.name} {'' if s.exact else '~'}{s.length:.2f} m"
                    labels.append((lab, main[len(main) // 2] + size * 0.01, col))
                if net_pts is None:
                    for key, (pt, _) in s.taps.items():
                        if pt is not None:
                            ball(np.asarray(pt) * 1e3, r * 1.9, (1.0, 0.85, 0.2))
                if s.closed_end is not None:
                    ce = np.asarray(s.closed_end, float) * 1e3
                    pl = [np.asarray(q, float) * 1e3 for q in (getattr(s, "view_lines", None) or s.polylines or [])
                          if len(q) > 1]
                    pl = [q if np.linalg.norm(q[0] - ce) <= np.linalg.norm(q[-1] - ce) else q[::-1] for q in pl]
                    pl = min(pl, key=lambda q: np.linalg.norm(q[0] - ce), default=None)   # the line from the end
                    if pl is not None and len(pl) > 2 and float(np.linalg.norm(pl[0] - ce)) < 3 * r:
                        pl = self.centred(pl, r * self.path_scale, closed_start=True)   # as drawn (B-168)
                        ce = pl[0]
                    c_, h_ = self.fit_closed_end(np.vstack([ce, pl]) if pl is not None else [ce], r * 1.6)
                    cube(c_, h_, (0.35, 0.37, 0.42) if net_pts is None else col)
            for f in s.forks:
                if f.error:
                    ball(np.asarray(f.point) * 1e3, size * 0.010, (0.9, 0.2, 0.2))
                elif details:
                    ball(np.asarray(f.point) * 1e3, size * 0.006, (0.55, 0.6, 0.7))
            for i, pr in enumerate(s.proposals):         # the interfaces Check paths proposes: ticked red, else grey
                c = pr["cut"]
                k = c.get("axis")
                nrm = np.eye(3)[k] if k is not None else np.asarray(c["normal"], float)
                on = pr.get("ticked")
                if highlight == (s.name, i):
                    if k is not None and c.get("clip"):  # the selected one over its whole piece of air
                        section(c, int(k), c["value"], (1.0, 0.85, 0.2), 0.6)
                    else:
                        disc(np.asarray(c["point"]) * 1e3, nrm, size * 0.045, (1.0, 0.85, 0.2), 0.75)
                elif on or details:
                    disc(np.asarray(c["point"]) * 1e3, nrm, size * 0.03, (0.9, 0.25, 0.25) if on else (0.6, 0.6, 0.62),
                         0.6 if on else 0.3)
            if details:
                for pk in getattr(s, "pockets", []) or []:
                    rr = float(np.clip(pk["volume"] ** (1 / 3) * 1e3 * 0.25, size * 0.004, size * 0.02))
                    ball(np.asarray(pk["centre"]) * 1e3, rr, (0.95, 0.6, 0.2) if pk["measurable"] else (0.6, 0.6, 0.62), 0.5)
                    labels.append((f"{pk['kind']} {pk['f_quarter']:.0f} Hz", np.asarray(pk["centre"]) * 1e3 + size * 0.01,
                                   (0.95, 0.6, 0.2)))
        if compare is not None:                          # the other method: its main centrelines dashed and thin
            for s in compare.spaces.values():
                pls = getattr(s, "view_lines", None) or s.polylines
                if s.kind == "chamber" or not pls:
                    continue
                pl = np.asarray(pls[min(getattr(s, "main", 0), len(pls) - 1)], float) * 1e3
                for seg in dashed(pl, size * 0.012):
                    tube(seg, size * 0.0025, colours.get(s.name, (0.8, 0.8, 0.8)), 0.8)
        if build is not None and (details or net_pts is None):   # interfaces and openings: discs where paths meet
            seen = set()
            for s in paths.spaces.values():
                for cp, ctr in s.ends.items():
                    sf = build.surfaces.get(cp)
                    if sf is None or cp in seen or sf.get("role") == "driver":
                        continue
                    seen.add(cp)
                    rr = float(np.clip(np.sqrt(sf["area"] / np.pi) * 1e3 * 0.5, size * 0.006, size * 0.03))
                    disc(np.asarray(ctr) * 1e3, sf["normal"], rr, self.ROLE_COLOURS.get(sf["role"], (0.9, 0.9, 0.9)), 0.8)
                    self.path_discs.append(self.path_actors[-1])
        for text, pos, col in labels:
            vt = vtkVectorText()
            vt.SetText(text)
            m = vtkPolyDataMapper()
            m.SetInputConnection(vt.GetOutputPort())
            f = vtkFollower()
            f.SetMapper(m)
            f.SetScale(*([size * 0.03] * 3))
            f.SetPosition(*pos)
            f.SetCamera(self.ren.GetActiveCamera())
            f.GetProperty().SetColor(*col)
            f.GetProperty().SetAmbient(1.0)                  # labels stay readable whatever the lighting
            f.GetProperty().SetDiffuse(0.0)
            f.SetPickable(False)
            f.SetUseBounds(False)
            self.ren.AddActor(f)
            self.path_actors.append(f)
        self._clip_paths()
        self._dim_overlays()
        self.mark_paths_stale(render=False)
        self.render()
        if self.field_hook is not None:                  # the pressure / velocity colouring replaces the lines
            self.field_hook()

    STALE_GREY, STALE_MIX, STALE_OPACITY = (0.62, 0.64, 0.67), 0.75, 0.3   # path lines of an earlier definition

    def mark_paths_stale(self, stale=None, render=True) -> bool:
        """The path lines, taps and markers drawn for an earlier definition: faded to grey and see-through until Check
        paths draws them again (the user, 9.12). stale None: asked of stale_hook with the paths drawn. Returns whether
        they are marked."""
        if stale is None:
            stale = self.paths_shown is not None and self.stale_hook is not None and bool(self.stale_hook(self.paths_shown))
        stale = bool(stale) and bool(self.path_actors)
        if stale == self.paths_stale:
            return stale
        grey = np.asarray(self.STALE_GREY)
        for a in self.path_actors:
            pr = a.GetProperty()
            if stale:
                a._swv_look = (pr.GetColor(), pr.GetOpacity())
                pr.SetColor(*((1 - self.STALE_MIX) * np.asarray(pr.GetColor()) + self.STALE_MIX * grey))
                pr.SetOpacity(min(pr.GetOpacity(), self.STALE_OPACITY))
            elif getattr(a, "_swv_look", None) is not None:
                pr.SetColor(*a._swv_look[0])
                pr.SetOpacity(a._swv_look[1])
        self.paths_stale = stale
        if render:
            self.render()
        return stale

    def set_field_menu(self, mode):
        """The Paths drop-down's tick: Lines, Pressure or Velocity."""
        a = getattr(self, "field_actions", {}).get(mode or "")
        if a is not None:
            a.setChecked(True)

    def draw_field(self, tubes, balls, lo, hi, cmap, marks=()):
        """Pressure or velocity along the paths: [(points mm, values or None)] as tubes coloured by value (cmap from
        lo to hi; None: thin grey), [(centre mm, radius mm, value or None)] as see-through spheres (None: grey),
        marks [point mm]: white rings where the flow enters or joins (the velocity steps there). The path actors are
        replaced; Settings > Check paths line thickness applies."""
        from vtkmodules.vtkCommonCore import vtkFloatArray, vtkLookupTable
        from vtkmodules.vtkFiltersCore import vtkTubeFilter
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper
        for a in self.path_actors:
            self.ren.RemoveActor(a)
        self.path_actors, self.path_tubes, self.path_lines = [], [], []
        self.paths_shown, self.paths_stale = None, False   # (the run's values: the Results header says when stale)
        self._field_parts = None
        if self.doc is None:
            return
        parts = dict(tubes=[], balls=[], actors=self.path_actors, lo=lo, hi=hi, cmap=cmap,   # for update_field
                     drawn=[], marks=[])                 # (the tubes' points and the rings as drawn, mm)
        moved = []                                       # (a tube's points as drawn before tube_in_air, after)
        lut = vtkLookupTable()
        lut.SetNumberOfTableValues(256)
        lut.SetRange(lo, hi)
        for k in range(256):
            lut.SetTableValue(k, *cmap(k / 255))
        lut.Build()
        size = float(np.linalg.norm(self.doc.bbox[3:] - self.doc.bbox[:3]) * 1e3)
        rn = size * 0.0045 * self.path_scale
        for pts, val in tubes:
            parts["tubes"].append(None)
            if len(pts) < 2:
                continue
            pts0 = self.as_drawn(pts)                    # where the line is drawn (B-168)
            pts, rad = self.tube_in_air(pts0, rn if val is not None else rn * 0.6, resample=False)   # B-110
            moved.append((np.asarray(pts0, float), np.asarray(pts, float)))
            parts["drawn"].append(np.asarray(pts, float))
            self.path_lines.append(np.asarray(pts, float))
            pd = _polydata(np.asarray(pts, float), lines=[range(len(pts))])
            ra = numpy_to_vtk(np.ascontiguousarray(rad, float), deep=True)
            ra.SetName("radius")
            pd.GetPointData().SetScalars(ra)             # the radius: thinner only where the passage is narrower
            if val is None:                              # no value here (a chamber in Velocity): thin and grey
                tf = vtkTubeFilter()
                tf.SetInputData(pd)
                tf.SetVaryRadiusToVaryRadiusByAbsoluteScalar()
                tf.SetNumberOfSides(12)
                tf.Update()
                a = self._actor(tf.GetOutput(), (0.55, 0.57, 0.61))
                a.SetPickable(False)
                self.ren.AddActor(a)
                self.path_actors.append(a)
                continue
            arr = vtkFloatArray()
            arr.SetName("value")
            arr.SetNumberOfValues(len(pts))
            for k, x in enumerate(val):
                arr.SetValue(k, float(x))
            pd.GetPointData().AddArray(arr)              # the colour: a named array beside the radius
            tf = vtkTubeFilter()
            tf.SetInputData(pd)
            tf.SetVaryRadiusToVaryRadiusByAbsoluteScalar()
            tf.SetNumberOfSides(16)
            tf.CappingOn()
            tf.Update()
            mp = vtkPolyDataMapper()
            mp.SetInputConnection(tf.GetOutputPort())     # a new frame: new scalars on pd (update_field)
            parts["tubes"][-1] = (pd, arr, len(pts))
            mp.SetLookupTable(lut)
            mp.SetScalarRange(lo, hi)
            mp.SetScalarModeToUsePointFieldData()
            mp.SelectColorArray("value")
            mp.ScalarVisibilityOn()
            a = vtkActor()
            a.SetMapper(mp)
            a.SetPickable(False)
            self.ren.AddActor(a)
            self.path_actors.append(a)
        for c, rad, val in balls:
            sp = vtkSphereSource()
            sp.SetCenter(*c)
            sp.SetRadius(max(rad, rn * 3))
            sp.SetThetaResolution(28)
            sp.SetPhiResolution(20)
            sp.Update()
            col = (0.6, 0.62, 0.66) if val is None else tuple(cmap(float(np.clip((val - lo) / max(hi - lo, 1e-9), 0, 1))))[:3]
            a = self._actor(sp.GetOutput(), col)
            a.GetProperty().SetOpacity(0.18 if val is None else 0.4)
            a.SetPickable(False)
            self.ren.AddActor(a)
            self.path_actors.append(a)
            parts["balls"].append(a if val is not None else None)
        for c in marks:                                  # where the flow enters or joins: a ring round the tube,
            c = self.as_drawn(np.atleast_2d(np.asarray(c, float)))[0]   # moved as the tube is (B-346)
            near = [(float(np.min(np.linalg.norm(a - c, axis=1))), a, b) for a, b in moved if len(a) == len(b)]
            if near:
                d_, a, b = min(near, key=lambda x: x[0])
                if d_ <= 4 * rn:                         # on its tube: where tube_in_air put that point
                    c = b[int(np.argmin(np.linalg.norm(a - c, axis=1)))]
            parts["marks"].append(np.asarray(c, float))
            sp = vtkSphereSource()
            sp.SetCenter(*np.asarray(c, float))
            sp.SetRadius(rn * 1.9)
            sp.SetThetaResolution(20)
            sp.SetPhiResolution(14)
            sp.Update()
            a = self._actor(sp.GetOutput(), (0.97, 0.97, 0.97))
            a.GetProperty().SetOpacity(0.55)
            a.SetPickable(False)
            self.ren.AddActor(a)
            self.path_actors.append(a)
        self._field_parts = parts
        self._clip_paths()
        self._dim_overlays()                             # (the port ends the coloured lines run through, B-370)
        self.render()

    def update_field(self, tube_values, ball_values) -> bool:
        """New values on the field drawn last (one animation frame): the same pieces, range and colour map; the
        tubes' scalars and the spheres' colours change, nothing is rebuilt. False when the actors shown are no
        longer that field's or the pieces differ (then draw_field)."""
        fp = getattr(self, "_field_parts", None)
        if fp is None or fp["actors"] is not self.path_actors or len(tube_values) != len(fp["tubes"]) \
                or len(ball_values) != len(fp["balls"]):
            return False
        if any(part is not None and (val is None or len(val) != part[2])
               for part, val in zip(fp["tubes"], tube_values)):
            return False
        lo, hi, cmap = fp["lo"], fp["hi"], fp["cmap"]
        for part, val in zip(fp["tubes"], tube_values):
            if part is None:
                continue
            pd, arr, _n = part
            vtk_to_numpy(arr)[:] = np.asarray(val, np.float32)   # the array's own memory
            arr.Modified()
            pd.Modified()
        for a, val in zip(fp["balls"], ball_values):
            if a is not None and val is not None:
                a.GetProperty().SetColor(*tuple(cmap(float(np.clip((val - lo) / max(hi - lo, 1e-9), 0, 1))))[:3])
        self.render()
        return True

    @property
    def controls(self) -> dict:
        """The mouse, File > Settings > Controls (CONTROLS: orbit, pan, orbit_invert_y, zoom_invert, zoom_step,
        zoom_to_pointer)."""
        return self.style.controls

    def set_controls(self, **kw):
        """Settings > Controls into the view. A pan on the orbit's button gives way: Shift + left pans."""
        c = self.style.controls
        c.update({k: v for k, v in kw.items() if k in CONTROLS})
        if c["orbit"] not in ("left", "middle", "right"):
            c["orbit"] = CONTROLS["orbit"]
        if c["pan"] not in ("shift_left", "middle", "right") or c["pan"] == c["orbit"]:
            c["pan"] = "shift_left"

    def wheel_step(self) -> float:
        """The zoom factor of one wheel notch: Settings > Controls > Zoom step, Auto 15 %."""
        pc = float(self.controls.get("zoom_step") or 0) or ZOOM_STEP_AUTO
        return 1.0 + min(max(pc, 1.0), 100.0) / 100.0

    def _wheel_zoom(self, x, y, forward):
        """Zoom in or out about the model point under the mouse: that point stays where it is on the screen.
        Settings > Controls: the direction inverted, the step, or about the view centre."""
        if self.doc is None:
            return
        ren, cam = self.ren, self.ren.GetActiveCamera()
        if self.controls.get("zoom_invert"):
            forward = not forward
        step = self.wheel_step()
        f = step if forward else 1.0 / step
        if not self.controls.get("zoom_to_pointer", True):
            if cam.GetParallelProjection():
                cam.SetParallelScale(cam.GetParallelScale() / f)
            else:
                cam.Dolly(f)
            self.render()
            return
        F, pos = np.asarray(cam.GetFocalPoint(), float), np.asarray(cam.GetPosition(), float)
        ren.SetWorldPoint(*F, 1.0)
        ren.WorldToDisplay()
        z = ren.GetDisplayPoint()[2]
        ren.SetDisplayPoint(x, y, z)                     # the cursor on the focal plane
        ren.DisplayToWorld()
        w = ren.GetWorldPoint()
        if abs(w[3]) < 1e-12:
            return
        P = np.asarray(w[:3], float) / w[3]
        d = (P - F) * (1.0 - 1.0 / f)
        if cam.GetParallelProjection():
            cam.SetParallelScale(cam.GetParallelScale() / f)
            cam.SetFocalPoint(*(F + d))
            cam.SetPosition(*(pos + d))
        else:
            cam.SetFocalPoint(*(F + d))
            cam.SetPosition(*(pos + d))
            cam.Dolly(f)
        self.render()

    def pick_display(self, x, y) -> int:
        """Face tag under display position (x, y) (VTK display coordinates), or -1."""
        if self.doc is None or not self.picker.Pick(x, y, 0, self.ren):
            return -1
        if self.picker.GetActor() is not self.actors["solid"]:
            return -1
        cid = self.picker.GetCellId()
        arr = self.actors["solid"].GetMapper().GetInput().GetCellData().GetArray("face")
        return int(arr.GetValue(cid)) if cid >= 0 else -1

    def world_to_display(self, xyz_mm):
        self.ren.SetWorldPoint(*xyz_mm, 1.0)
        self.ren.WorldToDisplay()
        x, y, _ = self.ren.GetDisplayPoint()
        return int(round(x)), int(round(y))

    def select_faces(self, tags):
        self.selected = [t for t in tags if t >= 0]
        d = self.doc.display if self.doc else None
        pd = vtkPolyData()
        src = self.actors["solid"].GetMapper().GetInput() if "solid" in self.actors else None
        fa = src.GetCellData().GetArray("face") if src is not None else None
        if d is not None and self.selected and fa is not None and src.GetNumberOfPolys():
            m = np.isin(vtk_to_numpy(fa), self.selected)   # the solid's own triangles and points: its depth (B-171)
            C = vtk_to_numpy(src.GetPolys().GetConnectivityArray()).reshape(-1, 3)[m]
            ca = vtkCellArray()
            ca.ImportLegacyFormat(numpy_to_vtkIdTypeArray(
                np.hstack([np.full((len(C), 1), 3), C]).astype(np.int64).ravel(), deep=True))
            pd.SetPoints(src.GetPoints())
            pd.SetPolys(ca)
        elif d is not None and self.selected:
            m = np.isin(d["face"], self.selected)
            pd = _polydata(d["points"] * 1e3, d["triangles"][m])
        self.actors["highlight"].GetMapper().SetInputData(pd)
        self.render()

    def show_row_faces(self, tags):
        """B-175: the faces of the rows selected in a tool's list, lit in the hover colour over the selection's, so
        the chosen row shows which face it is. [] clears."""
        a = self.actors.get("row_faces")
        if a is None:
            if self.doc is None or not tags:
                return
            a = self._actor(vtkPolyData(), theme.PREHIGHLIGHT)
            a.GetMapper().SetResolveCoincidentTopologyToPolygonOffset()
            a.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(-4, -4)
            self.actors["row_faces"] = a
            self.ren.AddActor(a)
        a.GetMapper().SetInputData(self._face_polydata(list(tags)) if tags and self.doc is not None else vtkPolyData())
        self._clip(a)
        self.render()

    def _filtered_face(self, x, y) -> int:
        """The face under the cursor; with a face filter (a tool's candidates, e.g. detected brace plates) the
        nearest candidate along the view ray, through the faces in front of it (as Detected openings)."""
        if self.face_filter is None:
            return self.pick_display(x, y)
        return next((t for t, _, _ in self.faces_under(x, y) if t in self.face_filter), -1)

    def set_candidates(self, free, used=()):
        """Faces a tool offers, drawn greyed (unlit) and seen through the cabinet (top layer, like a CAD highlight of
        hidden items): the free ones light, the ones taken dark. [] clears."""
        for k in ("cand", "cand_used"):
            a = self.actors.pop(k, None)
            if a is not None:
                self.ren_top.RemoveActor(a)
        if self.doc is not None:
            for key, tags, col, op_ in (("cand", list(free), (0.70, 0.74, 0.80), 0.45),
                                        ("cand_used", list(used), (0.30, 0.31, 0.34), 0.55)):
                if not tags:
                    continue
                a = self._actor(self._face_polydata(tags), col)
                p = a.GetProperty()
                p.SetOpacity(op_)
                p.SetAmbient(1.0)
                p.SetDiffuse(0.0)
                a.GetMapper().SetResolveCoincidentTopologyToPolygonOffset()
                a.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(-3, -3)
                self.actors[key] = a
                self.ren_top.AddActor(a)
        self.render()

    def show_air(self, tags, plate=(), mesh=None):
        """An air space and / or a plate shown through the cabinet (top layer): the space tinted blue - its own
        boundary `mesh` (m) when given, so only its air and nothing past its ends, else the faces around it - and
        the plate's faces in the accent colour (a space or a brace selected in the tree, the brace tool's chosen
        plate). Empty clears."""
        for k in ("air", "plate"):
            a = self.actors.pop(k, None)
            if a is not None:
                self.ren_top.RemoveActor(a)
        if self.doc is not None:
            for key, tg, col, op_ in (("air", list(tags or []), (0.35, 0.65, 1.0), 0.22),
                                      ("plate", list(plate or []), (0.24, 0.56, 0.90), 0.85)):
                if key == "air" and mesh is not None and len(mesh["triangles"]):
                    pd = _polydata(np.asarray(mesh["points"]) * 1e3, mesh["triangles"])
                elif tg:
                    pd = self._face_polydata(tg)
                else:
                    continue
                a = self._actor(pd, col)
                p = a.GetProperty()
                p.SetOpacity(op_)
                p.SetAmbient(1.0)
                p.SetDiffuse(0.0)
                self._clip(a)
                self.actors[key] = a
                self.ren_top.AddActor(a)
        self.render()

    def show_spaces(self, items):
        """Air spaces tinted through the cabinet (top layer), each in its own colour: [(mesh m, (r, g, b))] (the
        boundary tool's branch and trunk); [] clears."""
        for a in self.actors.pop("spaces", []):
            self.ren_top.RemoveActor(a)
        out = []
        for mesh, col in items or []:
            if self.doc is None or mesh is None or not len(mesh["triangles"]):
                continue
            a = self._actor(_polydata(np.asarray(mesh["points"]) * 1e3, mesh["triangles"]), col)
            p = a.GetProperty()
            p.SetOpacity(0.25)
            p.SetAmbient(1.0)
            p.SetDiffuse(0.0)
            a.SetPickable(False)
            self._clip(a)
            self.ren_top.AddActor(a)
            out.append(a)
        self.actors["spaces"] = out
        self.render()

    def show_heal(self, items):
        """Assembly healing marks drawn through the cabinet (top layer): joints to glue, holes to fill, what is left
        open, a body chosen in a list. items: [(mesh m, (r, g, b), opacity)]; [] clears."""
        for a in self.actors.pop("heal", []):
            self.ren_top.RemoveActor(a)
        out = []
        for mesh, col, op_ in items or []:
            if self.doc is None or mesh is None or not len(mesh["triangles"]):
                continue
            a = self._actor(_polydata(np.asarray(mesh["points"]) * 1e3, mesh["triangles"]), col)
            p = a.GetProperty()
            p.SetOpacity(op_)
            p.SetAmbient(0.6)
            p.SetDiffuse(0.5)
            a.SetPickable(False)
            self._clip(a)
            self.ren_top.AddActor(a)
            out.append(a)
        self.actors["heal"] = out
        self.render()

    def show_element(self, meshes):
        """The surfaces of the element selected in the tree, drawn through the cabinet (top layer) so it is clear
        where it is (as when its dialog is open); [] clears."""
        a = self.actors.pop("element", None)
        if a is not None:
            self.ren_top.RemoveActor(a)
        meshes = [m for m in meshes or [] if m is not None and len(m["triangles"])]
        if self.doc is not None and meshes:
            P, T, n0 = [], [], 0
            for m in meshes:
                P.append(np.asarray(m["points"]) * 1e3)
                T.append(np.asarray(m["triangles"]) + n0)
                n0 += len(m["points"])
            a = self._actor(_polydata(np.vstack(P), np.vstack(T)), (1.0, 1.0, 1.0))
            p = a.GetProperty()
            p.SetOpacity(0.7)
            p.SetAmbient(1.0)
            p.SetDiffuse(0.0)
            self._clip(a)
            self.actors["element"] = a
            self.ren_top.AddActor(a)
        self.render()

    # ---- hidden faces and Isolate -----------------------------------------------------------
    def hide_face(self, tag: int):
        """Hide one face (Alt+click, as in SolidWorks): not drawn and not picked, so the faces behind it can be
        clicked. "Show all" (the eye button) brings every hidden face back."""
        if self.doc is None or tag is None or tag < 0:
            return
        self.hidden.add(int(tag))
        self._apply_hidden()

    def show_all_faces(self):
        self.hidden, self.isolated = set(), None
        self._apply_hidden()

    def isolate(self, name: str | None, tags):
        """Show only the faces around one air space (the others hidden) until Exit Isolate (right-click menu, or Esc
        with no tool open); name None ends it and restores the faces hidden before."""
        if self.doc is None:
            return
        if name is None:
            if self.isolated is not None:
                self.hidden = set(self.isolated[1])
                self.isolated = None
                self._apply_hidden()
                if getattr(self, "_iso_section", False):     # the section the user had, back
                    self._iso_section = False
                    self.set_section(enabled=True)
            return
        before = self.isolated[1] if self.isolated is not None else set(self.hidden)
        keep = {int(t) for t in tags}
        self.hidden = {int(t) for t in self.doc.faces if int(t) not in keep}
        self.isolated = (name, before)
        if self.section["enabled"]:                      # the space's faces whole, not cut (VM5: it looked strange
            self._iso_section = True                     # with a section on); the section returns after
            self.set_section(enabled=False)
        self._apply_hidden()

    def faces_at_points(self, points_m, tol_mm: float = 0.5) -> set[int]:
        """Faces of the model through the given points (m): the face of the nearest display triangle whose plane
        passes within tol_mm of the point."""
        out = set()
        if self.doc is None or getattr(self, "_tri", None) is None or not len(points_m):
            return out
        A, E1, E2, F = self._tri
        C = A + (E1 + E2) / 3
        N = np.cross(E1, E2)
        nn = np.linalg.norm(N, axis=1)
        ok = nn > 1e-12
        N[ok] /= nn[ok, None]
        r = np.maximum(np.linalg.norm(E1, axis=1), np.linalg.norm(E2, axis=1))
        for q in np.atleast_2d(np.asarray(points_m, float)) * 1e3:
            d = np.linalg.norm(C - q, axis=1)
            near = np.where(ok & (d <= r + tol_mm))[0]
            if not len(near):
                continue
            plane = np.abs(((q - A[near]) * N[near]).sum(1))
            cand = near[plane <= tol_mm]
            if len(cand):                                 # the triangle containing the point (barycentric test)
                best = None
                for k in cand:
                    m = np.c_[E1[k], E2[k]]
                    uv = np.linalg.lstsq(m, q - A[k], rcond=None)[0]
                    out_by = max(0.0, -uv[0], -uv[1], uv[0] + uv[1] - 1)
                    if best is None or out_by < best[0]:
                        best = (out_by, k)
                if best[0] < 0.05:
                    out.add(int(F[best[1]]))
        return out

    def _apply_hidden(self):
        if self.doc is None:
            return
        d = self.doc.display
        s = self.surface
        if self.hidden:
            face = vtk_to_numpy(s.GetCellData().GetArray("face"))
            C = vtk_to_numpy(s.GetPolys().GetConnectivityArray()).reshape(-1, 3)
            keep = ~np.isin(face, list(self.hidden))
            pd = _polydata(vtk_to_numpy(s.GetPoints().GetData()), C[keep])
            if s.GetPointData().GetNormals() is not None:
                pd.GetPointData().SetNormals(s.GetPointData().GetNormals())
            fa = numpy_to_vtk(face[keep].astype(np.int32), deep=True)
            fa.SetName("face")
            pd.GetCellData().AddArray(fa)
        else:
            pd = s
        self.actors["solid"].GetMapper().SetInputData(pd)
        self.edge_hidden = np.array([bool(self.edge_faces.get(i)) and self.edge_faces[i] <= self.hidden
                                     for i in range(len(self.edge_polys))], bool)
        if self.edge_hidden.any():
            pts, lines, n = [], [], 0
            for i, poly in enumerate(self.edge_polys):
                if not self.edge_hidden[i]:
                    pts.append(poly)
                    lines.append(range(n, n + len(poly)))
                    n += len(poly)
            self.actors["edges"].GetMapper().SetInputData(_polydata(np.vstack(pts), lines=lines) if pts else vtkPolyData())
        else:
            self.actors["edges"].GetMapper().SetInputData(self.edges)
        self.selected = [t for t in self.selected if t not in self.hidden]
        self.select_faces(self.selected)
        self._hover_key = None
        self._set_hover(vtkPolyData())
        self._update_hidden_button()
        self.hiddenChanged.emit()
        self.render()

    def _update_hidden_button(self):
        b = self.buttons.get("hidden")
        if b is None:
            return
        b.setText(f"Show {len(self.hidden)} hidden" if self.hidden else "")
        b.setVisible(bool(self.hidden) and self.isolated is None)   # Isolate ends from the right-click menu / Esc

    def _right_click(self, x, y):
        """Right click without dragging (SolidWorks): a menu for the view - Exit Isolate, show hidden faces, hide
        or look normal to the face under the cursor, fit."""
        from PySide6.QtGui import QCursor
        from PySide6.QtWidgets import QMenu
        if self.doc is None:
            return
        tag = self.pick_display(x, y)
        m = QMenu(self)
        if self.isolated is not None:
            m.addAction(f"Exit Isolate: {self.isolated[0]}", lambda: self.isolate(None, []))
        if self.hidden and self.isolated is None:
            m.addAction(f"Show {len(self.hidden)} hidden faces", self.show_all_faces)
        if tag >= 0:
            m.addAction(f"Hide face {tag} (Alt+click)", lambda: self.hide_face(tag))
            if self._planar(tag):
                m.addAction("Normal to this face", lambda: self.normal_to(tag))
        m.addAction("Fit all (F)", self.fit)
        self._menu = m
        m.popup(QCursor.pos())

    # ---- state ---------------------------------------------------------------------------
    def _update_tag(self):
        if self.doc is None:
            return
        txt = MODE_TEXT[self.mode]
        if self.section["enabled"] and self.section["axis"] == 3:
            txt += f" · Section on a face plane, offset {self.section['value']:+.1f} mm"
        elif self.section["enabled"]:
            txt += f" · Section {'xyz'[self.section['axis']]} = {self.section['value']:.1f} mm"
        self._set_tag(txt)

    def _set_tag(self, txt):
        self.tag.setText(txt)
        self.tag.adjustSize()          # shrink with the text; leftover area would show stale pixels

    def camera_state(self) -> dict:
        cam = self.ren.GetActiveCamera()
        return dict(position=list(cam.GetPosition()), focal=list(cam.GetFocalPoint()), up=list(cam.GetViewUp()),
                    scale=cam.GetParallelScale(), angle=cam.GetViewAngle(), parallel=bool(cam.GetParallelProjection()))

    def set_camera_state(self, s: dict):
        cam = self.ren.GetActiveCamera()
        cam.SetPosition(*s["position"])
        cam.SetFocalPoint(*s["focal"])
        cam.SetViewUp(*s["up"])
        par = s.get("parallel", True)
        cam.SetParallelProjection(bool(par))
        if par and "parallel" in s and s.get("scale"):
            cam.SetParallelScale(s["scale"])
        elif par:                                        # saved in perspective (older projects): the same framing
            d = float(np.linalg.norm(np.asarray(s["position"]) - np.asarray(s["focal"])))
            cam.SetParallelScale(d * np.tan(np.radians(s.get("angle", cam.GetViewAngle()) / 2)))
        self.buttons["persp"].setChecked(not par)
        self.ren.ResetCameraClippingRange()
        self.render()

    def state(self) -> dict:
        on = dict(self.section) if self.section["enabled"] else None   # the section the tool opens on next: kept in
        return dict(mode=self.mode, section=dict(self.section), camera=self.camera_state(),   # the project, which
                    section_last=on or self._sec_last)                  # opens with the cut off (B-101)

    def restore(self, s: dict):
        if not s:
            return
        self.set_mode(s.get("mode", self.mode), render=False)
        sec = s.get("section")
        if sec and sec.get("axis") == 3 and sec.get("normal"):
            self.set_section(enabled=sec.get("enabled"), origin=sec["origin"], normal=sec["normal"], value=sec.get("value"))
        elif sec:
            self.set_section(enabled=sec.get("enabled"), axis=min(sec.get("axis", 2), 2), value=sec.get("value"))
        last = s.get("section_last")
        if isinstance(last, dict) and last.get("axis") is not None and last.get("value") is not None:
            self._sec_last = {k: (list(v) if isinstance(v, list) else v) for k, v in last.items()}
        if s.get("camera"):
            self.set_camera_state(s["camera"])

    _hold = 0                                    # > 0: renders held, one at the end (a click's several updates)
    _held = False

    def render(self):
        if self._hold:
            self._held = True
            return
        self.vtk.GetRenderWindow().Render()

    def _held_call(self, cb, *args):
        """A pick callback with its renders held: the tool's updates (preview, pieces, arrow, tints) drawn once
        (P18b: four renders per click on a large model)."""
        self._hold += 1
        try:
            return cb(*args)
        finally:
            self._hold -= 1
            if not self._hold and self._held:
                self._held = False
                self.render()

    def to_qimage(self):
        """Current render as a QImage (Qt's own grab cannot read the OpenGL surface)."""
        from PySide6.QtGui import QImage
        self.vtk.GetRenderWindow().Render()
        f = vtkWindowToImageFilter()
        f.SetInput(self.vtk.GetRenderWindow())
        f.ReadFrontBufferOff()
        f.Update()
        img = f.GetOutput()
        w, h, _ = img.GetDimensions()
        a = vtk_to_numpy(img.GetPointData().GetScalars()).reshape(h, w, -1)[::-1].copy()
        fmt = QImage.Format_RGB888 if a.shape[2] == 3 else QImage.Format_RGBA8888
        return QImage(a.data, w, h, a.strides[0], fmt).copy()

    def save_image(self, path, key=False):
        """The render as PNG, the view's size in device pixels. key (Results > Image): with the 3D field's colour key,
        its frequency, the drive and the phase drawn in (export_hook) when the field shows; without, the render alone
        (validation scripts)."""
        if key and self.export_hook is not None:
            from PySide6.QtGui import QImage, QPainter
            img = self.to_qimage().convertToFormat(QImage.Format_RGB32)
            dpr = img.width() / max(self.vtk.width(), 1)  # device pixels per logical pixel (Windows 125 / 150 %)
            img.setDevicePixelRatio(dpr)
            for dpm, dpi in ((img.setDotsPerMeterX, self.vtk.logicalDpiX()), (img.setDotsPerMeterY, self.vtk.logicalDpiY())):
                dpm(round(dpi / 0.0254))                 # the key's 8 pt text as on screen
            p = QPainter(img)
            drawn = self.export_hook(p, img.width() / dpr, img.height() / dpr)
            p.end()
            if drawn:
                if not img.save(str(path), "PNG"):
                    raise OSError(f"cannot write {path}")
                return
        self.render()
        f = vtkWindowToImageFilter()
        f.SetInput(self.vtk.GetRenderWindow())
        f.ReadFrontBufferOff()
        f.Update()
        w = vtkPNGWriter()
        w.SetFileName(str(path))
        w.SetInputConnection(f.GetOutputPort())
        w.Write()


def _on_motors(X, build) -> np.ndarray:
    """Per triangle X (n, 3, 3) mm: it lies on a driver's motor proxy (build.drivers[...]["motor"]: start, axis,
    radius, length m), its centre within 1 mm of the closed cylinder. Not the diaphragm in front of the proxy."""
    out = np.zeros(len(X), bool)
    if not len(X):
        return out
    C = X.mean(axis=1) * 1e-3
    for dn, bd in (getattr(build, "drivers", None) or {}).items():
        mo = (bd or {}).get("motor") or {}
        if not mo or not float(mo.get("length") or 0) > 0:
            continue
        st, ax = np.asarray(mo["start"], float), np.asarray(mo["axis"], float)
        ax = ax / max(np.linalg.norm(ax), 1e-12)
        sf = (getattr(build, "surfaces", None) or {}).get(dn) or {}
        off = abs(float((np.asarray(sf.get("centre", st - ax), float) - st) @ ax))   # the diaphragm this far before it
        tol = 1e-3
        t = (C - st) @ ax
        r = np.linalg.norm(C - st - t[:, None] * ax, axis=1)
        out |= (t >= -min(tol, 0.5 * off)) & (t <= float(mo["length"]) + tol) & (r <= float(mo["radius"]) + tol)
    return out


def _along_pair(p0, p1, step: float = 0.5):
    """A line's points (mm) and the same points as drawn, densified together every `step` mm along p0's arc: the move
    of a point between two vertices interpolated along its segment (B-346). Vertices kept."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    if len(p0) < 2 or len(p0) != len(p1):
        return p0, p1
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p0, axis=0), axis=1))]
    if not arc[-1] > 0:
        return p0, p1
    t = np.union1d(np.linspace(0.0, arc[-1], int(arc[-1] / step) + 2), arc)
    return (np.column_stack([np.interp(t, arc, p0[:, j]) for j in range(3)]),
            np.column_stack([np.interp(t, arc, p1[:, j]) for j in range(3)]))


def network_colours(lines) -> list:
    """One colour per line of the path network (theme.PATHS in order); a mirror image or a mirror arm takes its line's
    colour."""
    pal = [tuple(int(c[j:j + 2], 16) / 255 for j in (1, 3, 5)) for c in theme.PATHS]
    out, k = [], 0
    for ln in lines:
        src = ln.get("mirror_of") if ln.get("dotted") else ln.get("arm_of")
        if src is not None and int(src) < len(out):
            out.append(out[int(src)])
        else:
            out.append(pal[k % len(pal)])
            k += 1
    return out


def _span(build, name, axis):
    """The extent (m) of an air space of the build along the axis, or None."""
    if axis is None or build is None:
        return None
    for r in getattr(build, "regions", None) or []:
        if r.get("name") == name and r.get("bbox") is not None:
            bb = np.reshape(np.asarray(r["bbox"], float), (2, 3))
            return float(bb[0][int(axis)]), float(bb[1][int(axis)])
    return None


def _net_in_air(build, name, lines, step: float = 0.005) -> bool:
    """A network line runs inside the air space (its closed mesh, two points 5 mm apart or more): the network draws
    that space's line. Without a mesh: True (the network's own rule holds)."""
    r = next((x for x in getattr(build, "regions", None) or [] if x.get("name") == name), None)
    m = (r.get("mesh_closed") or r.get("mesh")) if r is not None else None
    if not m:
        return True
    from ..engine.path_network import in_closed
    P, T = np.asarray(m["points"], float), np.asarray(m["triangles"], int)
    lo, hi = P.min(axis=0) - 1e-3, P.max(axis=0) + 1e-3
    for ln in lines or []:
        L = np.asarray(ln.get("points") if isinstance(ln, dict) else ln, float)
        if len(L) < 2:
            continue
        X = np.vstack([np.linspace(L[i], L[i + 1], max(2, int(np.linalg.norm(L[i + 1] - L[i]) / step) + 1))[:-1]
                       for i in range(len(L) - 1)] + [L[-1:]])
        X = X[np.all((X >= lo) & (X <= hi), axis=1)]
        if len(X) >= 2 and int(np.count_nonzero(in_closed(P, T, X))) >= 2:
            return True
    return False


def _on_network(space, net_pts, axis=None, span=None) -> bool:
    """The space's main path runs along the network's lines (most of its points within the channel's half-width);
    for an extrusion compared in its section (a divided duct's path runs in one of its stacked passages), when the
    space reaches the network's layer (span: its extent along the axis, m). A space above or below that layer is
    compared in 3D: B-239, the large model's four pockets at the top and the bottom of the short channel lay over the short channel's line in
    the section and got no line."""
    pls = getattr(space, "view_lines", None) or space.polylines
    if not pls:
        return True
    from scipy.spatial import cKDTree
    pl = np.asarray(pls[min(getattr(space, "main", 0), len(pls) - 1)], float)
    if axis is not None and span is not None:
        layer = float(np.median(net_pts[:, int(axis)]))
        if not span[0] - 0.01 <= layer <= span[1] + 0.01:
            axis = None
    if axis is not None:
        pl, net_pts = np.delete(pl, axis, axis=1), np.delete(net_pts, axis, axis=1)
    S = space.volume / max(space.length, 1e-3)
    d = cKDTree(net_pts).query(pl)[0]
    return float(np.mean(d < max(0.05, 0.6 * np.sqrt(S)))) >= 0.5


def net_pieces(paths, build):
    """The network lines cut into one piece per air space (engine.path_pieces), or None."""
    try:
        from ..engine.path_pieces import for_paths
        return for_paths(paths, build)
    except Exception:                                    # noqa: BLE001 - the lines whole, in the line colours
        return None


def net_line_colours(net):
    """engine.path_pieces.line_colours for the network, or None."""
    try:
        from ..engine.path_pieces import line_colours
        return line_colours(net)
    except Exception:                                    # noqa: BLE001 - the lines in their own colours
        return None
