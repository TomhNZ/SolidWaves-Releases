"""SolidWaves logo: a basic speaker as a smooth solid with clean outlines; flat colours, no lighting; outer surfaces and
magnet green, moving to red on the cone. Until 24.11 it was drawn as an irregular triangle mesh with its edges shown:
the user, 24.11, "Removing the mesh styling, going to simple solid smooth outlines"."""
import sys
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

out = sys.argv[1]
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
SIZE = int(sys.argv[3]) if len(sys.argv) > 3 else 1024    # output pixels
RENDER = max(2048, 4 * SIZE) if SIZE >= 1024 else 4 * SIZE
LW = RENDER / SIZE / 2                                       # line widths were set for a 2x render

# profile (x along the axis, r radius) from the back cap to the dust cap; colour value per corner (0 green, 1 red)
prof = [(-1.30, 0.00, 0.00), (-1.30, 0.62, 0.05), (-0.70, 0.62, 0.10), (-0.62, 0.70, 0.10), (-0.05, 1.30, 0.20),
        (0.10, 1.30, 0.25), (0.10, 1.17, 0.35), (0.02, 1.10, 0.45), (-0.42, 0.40, 0.85), (-0.30, 0.30, 0.95),
        (-0.22, 0.17, 1.00), (-0.19, 0.00, 1.00)]
EDGE = 0.03                                                  # fine, even tessellation: the surface reads smooth

rows, corner = [], []
for a, b in zip(prof[:-1], prof[1:]):
    L = np.hypot(b[0] - a[0], b[1] - a[1])
    n = max(1, int(round(L / EDGE)))
    corner.append(len(rows))
    for k in range(n):
        t = k / n
        if k:                                                # interior rows move a little along the profile only
            t += 0.0                                        # no jitter: an even surface
        rows.append(np.add(a, t * np.subtract(b, a)))
corner.append(len(rows))
rows.append(np.array(prof[-1]))
rows = np.array(rows)

pts, val, ring = [], [], []                                  # each ring: its point ids
for i, (x, r, v) in enumerate(rows):
    if r == 0:
        ring.append([len(pts)])
        pts.append((x, 0.0, 0.0))
        val.append(v)
        continue
    n = max(6, int(round(2 * np.pi * r / EDGE)))
    th = 2 * np.pi * np.arange(n) / n                         # aligned rings: no seams
    ids = []
    for t in np.sort(th):                                    # points exactly on the surface: true to shape
        ids.append(len(pts))
        pts.append((x, r * np.cos(t), r * np.sin(t)))
        val.append(v)
    ring.append(ids)
pts, val = np.array(pts), np.array(val)


def ang(i):
    p = pts[i]
    return np.mod(np.arctan2(p[2], p[1]), 2 * np.pi)


tris = []
for A, B in zip(ring[:-1], ring[1:]):                        # stitch neighbouring rings by angle (advancing front)
    if len(A) == 1 or len(B) == 1:
        c, R = (A[0], B) if len(A) == 1 else (B[0], A)
        for j in range(len(R)):
            tris.append((c, R[j], R[(j + 1) % len(R)]))
        continue
    a0 = np.argmin([ang(i) for i in A])
    b0 = np.argmin([ang(i) for i in B])
    A = A[a0:] + A[:a0]
    B = B[b0:] + B[:b0]
    ta = np.unwrap([ang(i) for i in A] + [ang(A[0]) + 2 * np.pi])
    tb = np.unwrap([ang(i) for i in B] + [ang(B[0]) + 2 * np.pi])
    ia = ib = 0
    while ia < len(A) or ib < len(B):
        if ib >= len(B) or (ia < len(A) and ta[ia + 1] < tb[ib + 1]):
            tris.append((A[ia], A[(ia + 1) % len(A)], B[ib % len(B)]))
            ia += 1
        else:
            tris.append((A[ia % len(A)], B[(ib + 1) % len(B)], B[ib]))
            ib += 1
tris = np.array(tris)

# a smooth gradient: the profile's colour per point, interpolated across each triangle
s = np.clip(val, 0, 1)

vp = vtk.vtkPoints()
vp.SetData(numpy_to_vtk(pts, deep=True))
pd = vtk.vtkPolyData()
pd.SetPoints(vp)
ca = vtk.vtkCellArray()
ca.ImportLegacyFormat(numpy_to_vtkIdTypeArray(np.c_[np.full(len(tris), 3), tris].ravel().astype(np.int64), deep=True))
pd.SetPolys(ca)
pd.GetPointData().SetScalars(numpy_to_vtk(s, deep=True))

lut = vtk.vtkLookupTable()
import colorsys
lut.SetNumberOfTableValues(256)
for k in range(256):                                         # green (a little darker) -> yellow -> orange -> red
    t = k / 255
    val = 0.74 + 0.18 * min(1.0, t / 0.35)
    lut.SetTableValue(k, *colorsys.hsv_to_rgb(0.33 * (1 - t), 0.8, val), 1.0)

ren = vtk.vtkRenderer()
ren.SetBackground(1, 1, 1)
cam = ren.GetActiveCamera()

m = vtk.vtkPolyDataMapper()
m.SetInputData(pd)
m.SetLookupTable(lut)
m.SetScalarRange(0, 1)
m.SetScalarModeToUsePointData()
m.InterpolateScalarsBeforeMappingOn()
act = vtk.vtkActor()
act.SetMapper(m)
p = act.GetProperty()
p.SetLighting(False)                                        # no shading, no shadows
p.EdgeVisibilityOff()                                        # no mesh lines: a smooth solid
ren.AddActor(act)

# feature lines: the profile's corner rings and the silhouette keep the form crisp
loops = vtk.vtkCellArray()
for i in corner[1:]:
    if len(ring[i]) > 1 and rows[i][1] not in (0.17, 0.30, 0.40, 1.10):   # cone and cap edges drawn thicker below; none inside the cap
        loops.InsertNextCell(len(ring[i]) + 1, ring[i] + [ring[i][0]])
lp = vtk.vtkPolyData()
lp.SetPoints(vp)
lp.SetLines(loops)
cap = next(i for i in corner if rows[i][1] == 0.40)
bold = vtk.vtkCellArray()
for i in (next(i for i in corner if rows[i][1] == 1.10), cap):   # cone edge, dust cap edge
    bold.InsertNextCell(len(ring[i]) + 1, ring[i] + [ring[i][0]])
lift = pts.copy()                                            # the cap edge sits in a groove: draw it a little forward
lift[ring[cap], 0] += 0.02
bvp = vtk.vtkPoints()
bvp.SetData(numpy_to_vtk(lift, deep=True))
bp = vtk.vtkPolyData()
bp.SetPoints(bvp)
bp.SetLines(bold)
sil = vtk.vtkPolyDataSilhouette()
sil.SetInputData(pd)
sil.SetCamera(cam)
for src, width in ((sil, 6.0), (lp, 6.0), (bp, 10.0)):
    mm = vtk.vtkPolyDataMapper()
    if src is sil:
        mm.SetInputConnection(sil.GetOutputPort())
    else:
        mm.SetInputData(src)
    mm.ScalarVisibilityOff()
    mm.SetResolveCoincidentTopologyToPolygonOffset()
    la = vtk.vtkActor()
    la.SetMapper(mm)
    la.GetProperty().SetColor(0.1, 0.1, 0.12)
    la.GetProperty().SetLineWidth(width * LW)
    la.GetProperty().SetLighting(False)
    ren.AddActor(la)

cam.SetFocalPoint(-0.45, 0, 0)
cam.SetPosition(2.6 - 0.45, 1.5, 4.4)
cam.SetPosition(2.6, 1.5, 4.4)
cam.SetViewUp(0, 1, 0)
cam.ParallelProjectionOn()
ren.ResetCamera()
fp = np.array(cam.GetFocalPoint())
cam.Zoom(1.3)
rw = vtk.vtkRenderWindow()
rw.SetOffScreenRendering(1)
rw.SetSize(RENDER, RENDER)
rw.SetMultiSamples(8)
rw.AddRenderer(ren)
from PIL import Image


def grab(bg):
    ren.SetBackground(*bg)
    rw.Render()
    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(rw)
    w2i.ReadFrontBufferOff()
    w2i.Update()
    from vtk.util.numpy_support import vtk_to_numpy
    img = w2i.GetOutput()
    w_, h_, _ = img.GetDimensions()
    a = vtk_to_numpy(img.GetPointData().GetScalars()).reshape(h_, w_, -1)[::-1, :, :3]
    return a.astype(float) / 255


W, B = grab((1, 1, 1)), grab((0, 0, 0))
alpha = np.clip(1 - (W - B).mean(axis=2), 0, 1)
rgb = np.where(alpha[..., None] > 1e-3, B / np.maximum(alpha[..., None], 1e-3), 0)
rgba = np.dstack([np.clip(rgb, 0, 1), alpha])
im = Image.fromarray((rgba * 255).round().astype(np.uint8), "RGBA")

# centre the speaker: crop to its bounding box, pad evenly, scale to 1024 px
ys, xs = np.where(alpha > 0.02)
box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
side = int(max(box[2] - box[0], box[3] - box[1]) * 1.06)
canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
canvas.paste(im.crop(box), ((side - (box[2] - box[0])) // 2, (side - (box[3] - box[1])) // 2))
canvas.resize((SIZE, SIZE), Image.LANCZOS).save(out)
