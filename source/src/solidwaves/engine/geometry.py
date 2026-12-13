"""Geometry stage on top of Gmsh/OpenCASCADE: STEP import, air detection, openings, caps and regions.

Gmsh keeps one global model, so all work happens inside a `StepModel` context.  Inside the context
coordinates are in the STEP file's millimetres (Gmsh's OCC default); every value this module returns
is converted to SI (m, m^2, m^3).

The operations mirror the workflow proven on the user's test models:
  * air = (envelope box) minus (solid);  margin 0 gives the flush envelope, so openings are the air
    faces lying on the envelope (ICX method); a margin > 0 surrounds the box with outside air (port boxes);
  * caps are built from existing B-rep edges (rim click) or from a section plane clipped to the clicked
    air piece, never from typed coordinates alone;
  * fragmenting the air with the caps splits it into regions joined by the caps.
"""
from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass, field

import gmsh
import numpy as np

MM = 1e-3          # model unit -> m
AIR_SIDE_STEPS = (2e-5, 5e-5, 1e-4, 2.5e-4)   # m: air_side probes this close to a face first, before its 0.5 mm
TOL = 1e-6         # geometric tolerance in model units (mm)
SLIVER_M3 = 1e-5   # m³: a space under 10 cm³ is a sliver between touching faces (definition.SLIVER_VOLUME)
SUB_ROLES = ("interface", "throat", "mouth", "cap")   # surfaces split into one per pair of spaces (B-119)
SUB_LETTERS = "bcdefghijklmnopqrstuvwxyz"


def sub_surface_name(parent: str, k: int) -> str:
    """The k-th sub-surface of a surface cut into pieces between different pairs of spaces (k >= 1): "Interface 1b",
    "Interface 1c"; a name not ending in a number takes a space, "Mouth b". Past z: "Interface 1z27"."""
    tail = SUB_LETTERS[k - 1] if k <= len(SUB_LETTERS) else f"z{k + 1}"
    return f"{parent}{tail}" if parent[-1:].isdigit() else f"{parent} {tail}"


def sub_surface_parent(name: str, names) -> str | None:
    """The surface (in `names`) of which `name` is a sub-surface (sub_surface_name), or None: "Interface 1b" ->
    "Interface 1" when that is in names and "Interface 1b" is not."""
    if not isinstance(name, str) or name in names:
        return None
    for stem in (name[:-1], name[:-2] if name[-2:-1] == " " else None):
        if stem and name[-1] in SUB_LETTERS and stem in names:
            return stem
    head, sep, num = name.rpartition("z")
    head = head[:-1] if head.endswith(" ") and not head[:-1][-1:].isdigit() else head
    return head if sep and num.isdigit() and head in names else None


def is_seam(c: int) -> bool:
    """B-302: a seam, the line where a closed surface (a tube's wall, a cone) meets itself. The same face lies on both
    sides of it and it is twice in that face's boundary, so it bounds nothing. A user never picks it as an edge, and
    SolidWorks does not offer it either. An open shell's free edge also has one face, but only once in its boundary."""
    faces = {int(f) for f in gmsh.model.getAdjacencies(1, c)[0]}
    if len(faces) != 1:                                   # an edge between two faces, or a loose curve
        return False
    (f,) = faces
    return [abs(int(t)) for _, t in gmsh.model.getBoundary([(2, f)], combined=False, oriented=True)].count(c) == 2


@dataclass
class Face:
    tag: int
    type: str
    area: float              # m^2
    centre: np.ndarray       # m
    normal: np.ndarray       # unit, at the parametric centre
    bbox: np.ndarray         # m, (xmin, ymin, zmin, xmax, ymax, zmax)

    def fingerprint(self) -> dict:
        """Geometry-based identity that survives re-import (tags may change, shape does not)."""
        return dict(tag=int(self.tag), type=self.type, area=round(float(self.area), 9),
                    centre=[round(float(x), 7) for x in self.centre])


@dataclass
class Opening:
    face: int
    area: float
    centre: np.ndarray
    normal: np.ndarray       # outward (pointing away from the solid's envelope)
    shape: str
    size: tuple              # (diameter,) or (width, height) in m
    region: int = -1         # air volume the opening leads into
    rim: np.ndarray | None = None   # a point on the opening's edge loop (m)
    partial: bool = False    # the hole is partly covered by coplanar faces of other bodies: area and centre are those
                             # of the open part; a boundary on it is a section just inside (B1)
    outline: np.ndarray | None = None   # the hole's edge loop, in order (m, N x 3): what the view draws (V7)
    covers: tuple = ()       # outer loops (m) of the coplanar faces that close part of it (partial)

    def fingerprint(self) -> dict:
        return dict(centre=[round(float(x), 7) for x in self.centre], area=round(float(self.area), 9),
                    normal=[float(x) for x in self.normal], shape=self.shape,
                    rim=None if self.rim is None else [round(float(x), 7) for x in self.rim])


@dataclass
class Cap:
    name: str
    tag: int                 # surface tag (updated after fragmenting)
    centre: np.ndarray       # m
    normal: np.ndarray
    area: float              # m^2
    info: dict = field(default_factory=dict)


@dataclass
class Region:
    name: str
    tag: int
    volume: float            # m^3
    caps: list[str] = field(default_factory=list)


SMALL_OPENING = 3e-4             # m²: an opening below 3 cm² (about 20 mm across) is a hole, not a port or a mouth


def join_bodies(tags: list[int]) -> list[int]:
    """Separate bodies read from a STEP joined into one solid (OpenCASCADE fuse): faces where they touch are not air.
    The one join every path reads the geometry through: the build (StepModel) and the faceted tools (facets._load,
    B-270). Returns the solids after it."""
    if len(tags) < 2:
        return list(tags)
    out, _ = gmsh.model.occ.fuse([(3, tags[0])], [(3, t) for t in tags[1:]])
    gmsh.model.occ.synchronize()
    return [t for d, t in out if d == 3]


def gap_text(d_mm: float, at, where: str | None = None) -> str:
    """The near-flush warning (B5); where: "between inside air faces of Air 2", "outside" or None (not known yet:
    before the spaces are named)."""
    loc = f"faces {d_mm:.3f} mm apart at ({at[0]:.0f}, {at[1]:.0f}, {at[2]:.0f}) mm"
    if where == "outside":
        return (f"{loc}, on the outside of the cabinet. This nearly flush joint does not affect the enclosed air")
    return (f"{loc}{', ' + where if where else ''}. This nearly flush joint leaves a thin gap the air can pass. "
            "Close it in the CAD model")


class StepModel:
    """Context manager owning the Gmsh session for one imported STEP file."""

    def __init__(self, path: str, verbose: bool = False):
        self.path = str(path)
        self.verbose = verbose
        self.solids: list[int] = []
        self.air: list[int] = []
        self.caps: dict[str, Cap] = {}
        self.regions: dict[str, Region] = {}

    def __enter__(self):
        if gmsh.isInitialized():
            gmsh.finalize()
        gmsh.initialize(readConfigFiles=False)
        gmsh.option.setNumber("General.Terminal", 1 if self.verbose else 0)
        gmsh.model.add("solidwaves")
        gmsh.option.setNumber("Mesh.AngleToleranceFacetOverlap", 0.01)   # (deg) walls 0.01-0.1 deg off flush are
        self.occ.importShapes(self.path)                                  # meshed, not refused as overlapping (B5)
        self.occ.synchronize()
        self.solids = [t for _, t in gmsh.model.getEntities(3)]
        self.parts = len(self.solids)
        self.part_widths = []                            # mean thickness 2V/S of each body as read (model quality)
        if self.parts > 1:
            self.part_widths = [self._mean_width(t) for t in self.solids]
            # separate bodies (e.g. port panels touching the box) are joined: faces where they touch are not air
            self.solids = join_bodies(self.solids)
        self._solid_faces = [t for _, t in gmsh.model.getEntities(2)]
        self.bbox_mm = np.array(gmsh.model.getBoundingBox(-1, -1))
        return self

    def __exit__(self, *exc):
        gmsh.finalize()

    @property
    def occ(self):
        return gmsh.model.occ

    # ---- inspection ------------------------------------------------------------------------
    def face(self, tag: int) -> Face:
        o = self.occ
        lo, hi = gmsh.model.getParametrizationBounds(2, tag)
        n = np.array(gmsh.model.getNormal(tag, [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2]))
        return Face(tag, gmsh.model.getType(2, tag), o.getMass(2, tag) * MM ** 2,
                    np.array(o.getCenterOfMass(2, tag)) * MM, n, np.array(o.getBoundingBox(2, tag)) * MM)

    def _mean_width(self, vol: int) -> float:
        """Mean thickness of a body (m): twice its volume over its surface area. A panel of thickness t gives t."""
        o = self.occ
        area = sum(o.getMass(2, abs(t)) for _, t in gmsh.model.getBoundary([(3, vol)], oriented=False))
        return 2 * o.getMass(3, vol) / max(area, 1e-12) * MM

    def perimeter(self, tag: int) -> float:
        """Length of a face's edges (m), its holes' edges included."""
        return sum(self.occ.getMass(1, abs(c)) for _, c in gmsh.model.getBoundary([(2, tag)], oriented=False)) * MM

    def summary(self) -> dict:
        o = self.occ
        faces = [self.face(t) for t in self._solid_faces]
        return dict(
            solids=[dict(tag=t, volume=o.getMass(3, t) * MM ** 3, bbox=np.array(o.getBoundingBox(3, t)) * MM)
                    for t in self.solids],
            n_faces=len(faces),
            face_types=dict(Counter(f.type for f in faces)),
            size=(self.bbox_mm[3:] - self.bbox_mm[:3]) * MM,
            faces=faces,
            perimeters={t: self.perimeter(t) for t in self._solid_faces},
            part_widths=list(self.part_widths) or [self._mean_width(t) for t in self.solids],
        )

    def display_mesh(self, h: float | None = None, curvature: int = 24) -> dict:
        """Triangulation of the current B-rep faces for display and picking (SI units).

        Every triangle carries the tag of the face it belongs to; edges are the B-rep curves as
        polylines.  The display mesh is cleared afterwards, so it does not affect analysis meshes.
        """
        b = self.bbox_mm
        h_mm = (h / MM) if h else float(np.linalg.norm(b[3:] - b[:3]) / 40)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h_mm)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h_mm / 10)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curvature)
        gmsh.model.mesh.generate(2)
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        xyz = xyz.reshape(-1, 3)
        idx = np.zeros(int(tags.max()) + 1, int)
        idx[tags.astype(int)] = np.arange(len(tags))
        tris, face = [], []
        for _, s in gmsh.model.getEntities(2):
            _, _, en = gmsh.model.mesh.getElements(2, s)
            if len(en):
                t = idx[en[0].astype(int)].reshape(-1, 3)
                tris.append(t)
                face.append(np.full(len(t), s))
        edges = []
        for _, c in gmsh.model.getEntities(1):
            if is_seam(c):                                # B-302: no edge of the shape, not drawn or picked
                continue
            lo, hi = gmsh.model.getParametrizationBounds(1, c)
            n = 2 if gmsh.model.getType(1, c) == "Line" else 48
            edges.append((c, np.array(gmsh.model.getValue(1, c, np.linspace(lo[0], hi[0], n))).reshape(-1, 3) * MM))
        face_edges = {int(s): [abs(int(c)) for _, c in gmsh.model.getBoundary([(2, s)], oriented=False)]
                      for _, s in gmsh.model.getEntities(2)}
        gmsh.model.mesh.clear()
        return dict(points=xyz * MM, triangles=np.vstack(tris), face=np.concatenate(face), edges=edges,
                    face_edges=face_edges)

    def panel_thicknesses(self, max_thickness: float = 0.040, min_thickness: float = 0.0005) -> list[float]:
        """Distances [m] between facing parallel planar faces with solid between them (rounded to 0.01 mm).
        Faces closer than `min_thickness` are two sides of one joint (leaning panels meeting), not a panel."""
        planes = [self.face(t) for t in self._solid_faces if gmsh.model.getType(2, t) == "Plane"]
        out = set()
        for f, g in itertools.combinations(planes, 2):
            if f.normal @ g.normal < -0.999:
                d = (g.centre - f.centre) @ f.normal
                if -max_thickness < d < -min_thickness:
                    out.add(round(-d / MM, 2) * MM)
        return sorted(out)

    def tight_bbox_mm(self) -> np.ndarray:
        """Bounding box from points on every edge (OCC's own box is loose for spline surfaces)."""
        P = np.vstack([self._curve_points(c, 32) for _, c in gmsh.model.getEntities(1)])
        return np.r_[P.min(0), P.max(0)]

    def face_samples(self, tag: int, n: int = 5) -> tuple[np.ndarray, np.ndarray]:
        """Points (mm) and unit normals on an n x n grid of the face's parameter range, inside the trimmed face."""
        lo, hi = gmsh.model.getParametrizationBounds(2, tag)
        uv = [(lo[0] + a * (hi[0] - lo[0]), lo[1] + b * (hi[1] - lo[1]))
              for a in np.linspace(0.02, 0.98, n) for b in np.linspace(0.02, 0.98, n)]
        uv = [p for p in uv if gmsh.model.isInside(2, tag, list(p), parametric=True)] or \
            [((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)]
        flat = [x for p in uv for x in p]
        X = np.array(gmsh.model.getValue(2, tag, flat)).reshape(-1, 3)
        N = np.array(gmsh.model.getNormal(tag, flat)).reshape(-1, 3)
        return X, N

    def _face_kind(self, tag: int, axis: int) -> str:
        """'wall' (parallel to the axis everywhere), 'cap' (a plane normal to the axis) or 'other'."""
        _, N = self.face_samples(tag)
        if np.all(np.abs(N[:, axis]) < 1e-4):
            return "wall"
        if gmsh.model.getType(2, tag) == "Plane" and np.all(np.abs(N[:, axis]) > 1 - 1e-6):
            return "cap"
        return "other"

    def extrusion_check(self, axis: int = 2) -> dict:
        """Model-wide 2.5D test (shown in the tree; Tier 1 decides per line with `region_extrusion`): do the
        inner walls parallel to `axis` - planar or curved - all span one height, with nothing slanted inside?

        Walls on the outer skin (on the envelope, or spanning the full envelope height) are left out; faces that
        are neither walls nor planes normal to the axis count against an extrusion unless they touch the
        envelope (outer round-overs, cut-outs through outer panels)."""
        faces = self.solid_faces()
        if getattr(self, "envelope_mm", None) is None:
            bb = self.tight_bbox_mm()
        else:                                            # (the air's envelope is no part of the solid)
            ext = [self._face_extent_mm(t) for t in faces]
            bb = np.r_[np.min([lo for lo, _ in ext], 0), np.max([hi for _, hi in ext], 0)]
        walls, others = [], 0
        for t in faces:
            kind = self._face_kind(t, axis)
            f = self.face(t)
            lo, hi = self._face_extent_mm(t)
            if kind == "other":
                touches = np.any(np.abs(lo - bb[:3]) < 1e-3) or np.any(np.abs(hi - bb[3:]) < 1e-3)
                others += 0 if (touches or self._is_cutout(t)) else 1
                continue
            if kind != "wall":
                continue
            k = int(np.argmax(np.abs(f.normal)))
            on_env = gmsh.model.getType(2, t) == "Plane" and \
                min(abs(f.centre[k] / MM - bb[k]), abs(f.centre[k] / MM - bb[k + 3])) < 1e-3
            full = abs(lo[axis] - bb[axis]) < 1e-3 and abs(hi[axis] - bb[axis + 3]) < 1e-3
            if not on_env and not full:
                walls.append((round(lo[axis], 3), round(hi[axis], 3)))
        spans = sorted(set(walls))
        ok = len(spans) == 1 and others == 0
        return dict(ok=ok, n_faces=len(walls), spans_mm=spans, others=others,
                    height=(spans[0][1] - spans[0][0]) * MM if len(spans) == 1 else None)

    def _is_cutout(self, tag: int, max_depth_mm: float = 40.0) -> bool:
        """A cylindrical face through a panel (a driver or port cut-out): its depth, area / (pi x diameter), is a
        panel thickness. It does not stop a 2.5D line: the line extraction exempts its drivers' cut-outs."""
        if gmsh.model.getType(2, tag) != "Cylinder":
            return False
        lo, hi = self._face_extent_mm(tag)
        d = float(np.sort(hi - lo)[-1])
        return d > 0 and self.face(tag).area / MM ** 2 / (np.pi * d) <= max_depth_mm

    ENV_TOL_MM = 0.01                # a face lies on the air's envelope within this

    def solid_faces(self) -> list[int]:
        """The solid's faces under the tags the model holds now. Before the air is made: the solid's own. After it
        (make_air cuts the solid away, a build splits the air at its surfaces and cuts the motor proxies out): the
        faces that bound one air volume, less the envelope's and the bodies' (B-309: the list read before the build
        named faces that no longer exist)."""
        env = getattr(self, "envelope_mm", None)
        if env is None:
            return list(self._solid_faces)
        n = Counter(abs(t) for _, v in gmsh.model.getEntities(3)
                    for _, t in gmsh.model.getBoundary([(3, v)], oriented=False))
        tol = self.ENV_TOL_MM
        out = []
        for t, k in n.items():
            if k != 1:                                   # between two air volumes: a surface of the definition
                continue
            b = np.array(self.occ.getBoundingBox(2, t))
            if any(abs(b[i] - e) < tol and abs(b[i + 3] - e) < tol for i in range(3) for e in (env[i], env[i + 3])):
                continue
            out.append(t)
        body = set()
        for bd in getattr(self, "bodies", None) or []:
            body.update(t for t in out if self._on_body(t, bd))
        return sorted(t for t in out if t not in body)

    def extrusion_any(self) -> dict:
        """`extrusion_check` along z, x and y: the first axis that passes (with "axis"), else the z result."""
        out = None
        for k in (2, 0, 1):
            r = dict(self.extrusion_check(k), axis=k)
            if r["ok"]:
                return r
            out = out or r
        return out

    def _face_extent_mm(self, tag: int) -> tuple[np.ndarray, np.ndarray]:
        """Tight extent of a face from points on its boundary edges (mm)."""
        cs = [abs(c) for _, c in gmsh.model.getBoundary([(2, tag)], oriented=False)]
        P = np.vstack([self._curve_points(c, 24) for c in cs]) if cs else self.face_samples(tag)[0]
        return P.min(0), P.max(0)

    def region_extrusion(self, vol: int, axis: int = 2, ends=(), exempt=()) -> dict:
        """Can the air region `vol` be extracted on a 2D section normal to `axis` (a 2.5D line)?

        Every face of the region must be a wall parallel to the axis (planar or curved) spanning the region's
        full height, or a plane normal to the axis at its bottom or top; the line's two end surfaces (`ends`,
        cap names) must be walls, so the flow runs in the section plane. Faces of the caps in `exempt` (drivers
        tapped into the line) and faces sharing an edge with them (their cut-outs) are left out.
        Returns ok, height (m), span (mm) and, when not ok, the reason in words."""
        def cap_faces(names):
            out = set()
            for nm in names:
                c = self.caps.get(nm)
                if c is not None:
                    out.update(c.info.get("fragments", [c.tag]))
            return out
        end_f, ex_f = cap_faces(ends), cap_faces(exempt)
        edges = lambda t: {abs(c) for _, c in gmsh.model.getBoundary([(2, t)], oriented=False)}   # noqa: E731
        ex_edges = set().union(*[edges(t) for t in ex_f]) if ex_f else set()
        faces = [t for t in self.boundary_faces(vol) if t not in ex_f and not (edges(t) & ex_edges)]
        bodies, body_f = self.inner_bodies(faces, axis)
        faces = [t for t in faces if t not in body_f]
        if not faces:                                    # a short space whose every face meets a driver cut-out
            return dict(ok=False, height=None, span=None,
                        reason="every face of the space meets a driver's cut-out: no walls to extrude")
        z0 = min(self._face_extent_mm(t)[0][axis] for t in faces)
        z1 = max(self._face_extent_mm(t)[1][axis] for t in faces)
        name = "xyz"[axis]
        for t in end_f:
            if t in faces and self._face_kind(t, axis) != "wall":
                return dict(ok=False, height=None, span=None,
                            reason=f"an end of the line is not parallel to {name}: the flow leaves the section plane")
        # a planar wall split into coplanar pieces (e.g. where a removed brace met it) spans the height together
        planes = {}
        for t in faces:
            if gmsh.model.getType(2, t) == "Plane" and self._face_kind(t, axis) == "wall":
                f = self.face(t)
                nn = f.normal / np.linalg.norm(f.normal) * np.sign(f.normal[int(np.argmax(np.abs(f.normal)))])
                key = (tuple(np.round(nn, 4)), round(float(f.centre @ nn) / MM, 2))
                planes.setdefault(key, []).append(self._face_extent_mm(t))
        def covered(lo, hi):                                 # the coplanar pieces cover z0..z1 together
            nn = None
            for key, ext in planes.items():
                if any(np.allclose(e[0], lo) and np.allclose(e[1], hi) for e in ext):
                    nn = ext
                    break
            if nn is None:
                return False
            iv = sorted((e[0][axis], e[1][axis]) for e in nn)
            top = iv[0][0]
            if abs(top - z0) > 1e-3:
                return False
            for a, b2 in iv:
                if a > top + 1e-3:
                    return False
                top = max(top, b2)
            return abs(top - z1) <= 1e-3
        for t in faces:
            kind = self._face_kind(t, axis)
            lo, hi = self._face_extent_mm(t)
            if kind == "other":
                return dict(ok=False, height=None, span=None,
                            reason=f"a face is slanted or curved across {name}, so it is no extrusion along {name}")
            if kind == "wall" and (abs(lo[axis] - z0) > 1e-3 or abs(hi[axis] - z1) > 1e-3) and not covered(lo, hi):
                return dict(ok=False, height=None, span=None,
                            reason=f"a wall spans {name} {lo[axis]:.1f}..{hi[axis]:.1f} mm, not the full "
                                   f"{z0:.1f}..{z1:.1f} mm. A step, a port or another feature lies along {name}")
            if kind == "cap" and min(abs(lo[axis] - z0), abs(lo[axis] - z1)) > 1e-3:
                return dict(ok=False, height=None, span=None,
                            reason=f"a face normal to {name} lies at {name} = {lo[axis]:.1f} mm, inside the line")
        return dict(ok=True, height=(z1 - z0) * MM, span=(round(z0, 3), round(z1, 3)), reason="", bodies=bodies)

    def cutout_bores(self, vol: int, exempt, axis: int) -> list[dict]:
        """B-308: the cut-out bores of the driver caps in `exempt` that open into the space `vol`, for a 2.5D section
        along `axis`: dict(start, axis, radius, length; m, the axis unit) per cap whose bore is a cylinder (the
        cylindrical faces of the space sharing an edge with the cap) with its axis in the section plane. The bore
        runs from the cap's plane out into the space. The section shows it across the whole depth. Tier 1 keeps
        its air to the cylinder's (tier1.section_thickness). A cap normal to the axis (a driver in an end panel of
        the extrusion) has its bore along the axis, beyond the span: the section adds its depth over the cut-out."""
        edges = lambda t: {abs(c) for _, c in gmsh.model.getBoundary([(2, t)], oriented=False)}   # noqa: E731
        out = []
        mine = self.boundary_faces(vol)
        for nm in exempt:
            c = self.caps.get(nm)
            if c is None:
                continue
            cf = list(c.info.get("fragments", [c.tag]))
            ce = set().union(*[edges(t) for t in cf])
            cyl = [t for t in mine if t not in cf and edges(t) & ce and gmsh.model.getType(2, t) == "Cylinder"]
            if not cyl:
                continue
            f = self.face(cf[0])
            n = np.asarray(f.normal, float)
            n = n / (np.linalg.norm(n) or 1.0)
            if 1e-3 < abs(n[axis]) < 1 - 1e-3:               # a slanted bore: not on the section
                continue
            P0 = np.asarray(f.centre, float) / MM            # the cap's centre (mm)
            sides = {}                                       # a diaphragm inside the space: a bore on each side
            for t in cyl:
                X = np.vstack([self.face_samples(t, 5)[0]] + [self._curve_points(e, 24) for e in edges(t)])
                sides.setdefault(1 if np.median((X - P0) @ n) >= 0 else -1, []).append(X)
            for sg, Xs in sorted(sides.items()):
                d = np.vstack(Xs) - P0
                along = d @ (sg * n)
                rad = np.linalg.norm(d - np.outer(along, sg * n), axis=1)
                L = float(along.max())
                if L <= TOL:
                    continue
                out.append(dict(cap=nm, start=(P0 * MM).tolist(), axis=(sg * n).tolist(),
                                radius=float(np.median(rad)) * MM, length=L * MM))
        return out

    BODY_TOL_MM = 0.05               # a face lies on a body's surface within this
    BODY_AREA = 0.995                # a body's faces in the space hold at least this share of its whole surface
    BODY_SPAN = 0.9                  # a body spans at most this share of the space's height along the axis

    def inner_bodies(self, faces, axis: int) -> tuple[list, set]:
        """The bodies cut from the air (subtract_cylinder: motor proxies) that stand whole inside a space with these
        boundary faces: (bodies, their faces). A body counts when its faces here hold its whole surface (none in a
        panel or another space) and it spans less than BODY_SPAN of the space's height along `axis`. Its faces do not
        stop the space's 2.5D test: Tier 1 measures the space on its section with the body's depth taken out
        (tier1._section_mesh, the section's thickness)."""
        bodies = getattr(self, "bodies", None) or []
        if not bodies or not faces:
            return [], set()
        out, used = [], set()
        z0 = min(self._face_extent_mm(t)[0][axis] for t in faces)
        z1 = max(self._face_extent_mm(t)[1][axis] for t in faces)
        for bd in bodies:
            a = np.asarray(bd["axis"], float)
            r, L = bd["radius"] / MM, bd["length"] / MM
            mine, area = [], 0.0
            for t in faces:
                if self._on_body(t, bd):
                    mine.append(t)
                    area += self.occ.getMass(2, t)
            full = 2 * np.pi * r * L + 2 * np.pi * r * r
            ext = 2 * (r * np.sqrt(max(1 - a[axis] ** 2, 0.0))) + L * abs(a[axis])   # the body's extent along axis
            if mine and area >= self.BODY_AREA * full and ext < self.BODY_SPAN * (z1 - z0):
                out.append(dict(bd))
                used.update(mine)
        return out, used

    def _on_body(self, t: int, bd: dict) -> bool:
        """Whether face t lies on the surface of the cylinder body bd (subtract_cylinder's record)."""
        P, a = np.asarray(bd["start"], float) / MM, np.asarray(bd["axis"], float)
        r, L = bd["radius"] / MM, bd["length"] / MM
        tol = self.BODY_TOL_MM
        ends = np.array([P, P + a * L])                  # the body's box: a face outside it is not the body's
        lo, hi = self._face_extent_mm(t)
        if np.any(lo < ends.min(0) - r - tol) or np.any(hi > ends.max(0) + r + tol):
            return False
        X = np.vstack([self.face_samples(t, 3)[0], *[self._curve_points(abs(c), 8) for _, c in
                                                    gmsh.model.getBoundary([(2, t)], oriented=False)]])
        d = X - P
        ax_ = d @ a
        rad = np.linalg.norm(d - np.outer(ax_, a), axis=1)
        on = (ax_ > -tol) & (ax_ < L + tol) & (rad < r + tol) & \
            ((np.abs(rad - r) < tol) | (np.abs(ax_) < tol) | (np.abs(ax_ - L) < tol))
        return bool(on.all())

    # ---- air ------------------------------------------------------------------------------
    # ---- braces: plates of panel material in the air -----------------------------------------
    def _solid_at(self, p_mm) -> bool:
        return any(gmsh.model.isInside(3, v, [float(x) for x in p_mm]) > 0 for v in self.solids)

    def _face_side(self, tag: int, c_mm, n) -> np.ndarray | None:
        """The side of a planar face the solid is on (unit vector), probed 0.5 mm off a point of the face: its
        centroid, or - when that lies in a hole (a brace with a large lightening hole) - points 2 mm in from its
        edges."""
        def probe(p):
            a, b = self._solid_at(p - n * 0.5), self._solid_at(p + n * 0.5)
            return -n if a and not b else (n if b and not a else None)
        got = probe(np.asarray(c_mm, float))
        if got is not None:
            return got
        u = _perp(n)
        w = np.cross(n, u)
        for _, cv in gmsh.model.getBoundary([(2, tag)], oriented=False):
            for q in self._curve_points(abs(int(cv)), 6)[1:-1]:
                for d in (u, -u, w, -w):
                    got = probe(q + 2.0 * d)
                    if got is not None:
                        return got
        return None

    def _loops(self, tag: int, n: np.ndarray) -> list[tuple[float, np.ndarray, float]]:
        """(area [m^2], centroid [m], diameter [m] when the loop is round, else 0) of each boundary loop of a planar
        face, largest first (convex loops)."""
        u = _perp(n)
        w = np.cross(n, u)
        out = []
        for curves in self.occ.getCurveLoops(tag)[1]:
            P = np.vstack([self._curve_points(abs(int(c)), 24) for c in curves]) * MM
            if len(P) < 3:
                continue
            q = np.c_[P @ u, P @ w]
            ang = np.arctan2(q[:, 1] - q[:, 1].mean(), q[:, 0] - q[:, 0].mean())     # sampled points in angular order
            q = q[np.argsort(ang)]
            # round: one radius within 4 %, from the box centre (a closed curve's samples repeat its start point,
            # which pulls the mean off the centre)
            r = np.linalg.norm(q - (q.min(axis=0) + q.max(axis=0)) / 2, axis=1)
            rnd = 2 * float(r.mean()) if r.mean() > 0 and np.ptp(r) < 0.04 * r.mean() else 0.0
            out.append((0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1))),
                        P.mean(axis=0), rnd))
        return sorted(out, key=lambda t: -t[0])

    def plate(self, tag: int, min_t: float = 0.003, max_t: float = 0.060, edges: bool = True) -> dict | None:
        """The plate a planar face of the solid belongs to: the parallel face behind it, `min_t`..`max_t` away,
        with solid between them. Returns dict(face, opposite, thickness, normal (out of the plate on this face),
        centre (mid-plane, m), area, open_area, holes, hole_radius, bbox) or None."""
        if gmsh.model.getType(2, tag) != "Plane":            # an edge face (a rounded end): the plate of the flat
            near = set()                                     # face next to it that has it as an edge (B-351)
            for _, cv in gmsh.model.getBoundary([(2, tag)], oriented=False):
                near.update(int(x) for x in gmsh.model.getAdjacencies(1, abs(int(cv)))[0])
            for t in sorted(near & set(self._solid_faces) - {tag}, key=lambda t: -self.face(t).area):
                if gmsh.model.getType(2, t) == "Plane":
                    pl = self.plate(t, min_t, max_t)
                    if pl is not None and tag in pl["edges"]:
                        return pl
            return None
        f = self.face(tag)
        n = f.normal / np.linalg.norm(f.normal)
        side = self._face_side(tag, f.centre / MM, n)
        if side is None:
            return None
        inward = side
        ax = [k for k in range(3) if abs(inward[k]) < 0.5]
        best = None
        for t in self._solid_faces:
            if t == tag or gmsh.model.getType(2, t) != "Plane":
                continue
            g = self.face(t)
            if abs(g.normal @ n) < 0.999:
                continue
            d = float((g.centre - f.centre) @ inward)
            if not (min_t <= d <= max_t):
                continue
            fb, gb = f.bbox, g.bbox
            if any(gb[k + 3] < fb[k] + 1e-4 or gb[k] > fb[k + 3] - 1e-4 for k in ax):
                continue                                     # not behind this face
            if best is None or d < best[1]:
                best = (t, d)
        if best is None:
            return None
        mid = inward * best[1] / 2 / MM                      # into the plate's mid-plane
        loops = [(a, d) for a, ctr, d in self._loops(tag, n)[1:] if not self._solid_at(ctr / MM + mid)]   # air inside
        holes = [a for a, _ in loops]                                                                    # : a hole
        open_area = float(sum(holes))
        edges = self._plate_edges(tag, best[0], f.centre, inward, best[1]) if edges else []
        vol = best[1] * f.area + sum(e["volume"] for e in edges)
        return dict(face=tag, opposite=best[0], thickness=best[1], normal=-inward, centre=f.centre + inward * best[1] / 2,
                    face_centre=f.centre, area=f.area + open_area, face_area=f.area, open_area=open_area, holes=len(holes),
                    hole_radius=float(np.sqrt(np.mean(holes) / np.pi)) if holes else 0.0, bbox=f.bbox,
                    round_holes=sorted((d for _, d in loops if d > 0), reverse=True),
                    edges=[e["face"] for e in edges], edge_boxes=[e["box"] for e in edges if e["box"] is not None],
                    volume=float(vol))

    def _face_samples(self, tag: int, n: int = 9) -> np.ndarray:
        """Points (mm) on a face: its boundary curves and a grid over its parameters, inside the face."""
        pts = [self._curve_points(abs(int(c)), 16) for _, c in gmsh.model.getBoundary([(2, tag)], oriented=False)]
        lo, hi = gmsh.model.getParametrizationBounds(2, tag)
        uv = np.array([(u, v) for u in np.linspace(lo[0], hi[0], n) for v in np.linspace(lo[1], hi[1], n)])
        X = np.array(gmsh.model.getValue(2, tag, uv.ravel())).reshape(-1, 3)
        ins = [gmsh.model.isInside(2, tag, list(q), parametric=True) > 0 for q in uv]
        pts.append(X[np.asarray(ins, bool)])
        return np.vstack([p for p in pts if len(p)]) if any(len(p) for p in pts) else np.zeros((0, 3))

    @staticmethod
    def _normal_along(tag: int, n) -> tuple[float, float]:
        """(least, largest) |normal . n| of a face over 5 x 5 points of its parameters. B-386: below 0.02 everywhere a
        side square to a plate, which the extruded flat face fills; above 0.98 everywhere a face parallel to it."""
        lo, hi = gmsh.model.getParametrizationBounds(2, tag)
        uv = np.array([(u, v) for u in np.linspace(lo[0], hi[0], 5) for v in np.linspace(lo[1], hi[1], 5)])
        a = np.abs(np.array(gmsh.model.getNormal(tag, uv.ravel())).reshape(-1, 3) @ np.asarray(n, float))
        return (float(a.min()), float(a.max())) if len(a) else (0.5, 0.5)

    def _plate_edges(self, tag: int, opposite: int, c_face, inward, t: float) -> list[dict]:
        """The plate's edge faces: faces of the solid next to its two flat faces that lie within its thickness (a
        rounded end, a fillet, a flat strip, a hole's wall). B-351, Lonely TH18's mouth brace: a 15 mm plate with
        two half-cylinder ends, 93.7 cm³ that stayed solid when the plate was filled with air. Each with the box
        (mm, in the plate's frame: origin, axes u, w, n, extents) it reaches beyond the flat face's outline, through
        the whole thickness, and its volume estimate (m³)."""
        n = np.asarray(inward, float) / np.linalg.norm(inward)
        c0 = np.asarray(c_face, float) / MM
        t_mm = t / MM
        near, outline = set(), set()
        for ft in (tag, opposite):
            for _, cv in gmsh.model.getBoundary([(2, ft)], oriented=False):
                up, _ = gmsh.model.getAdjacencies(1, abs(int(cv)))
                near.update(int(x) for x in up)
            loops = [[abs(int(c)) for c in cs] for cs in self.occ.getCurveLoops(ft)[1]]
            if loops:                                        # the outer loop: the widest (the others: holes)
                outline.update(max(loops, key=lambda cs: float(np.ptp(np.vstack([self._curve_points(c, 8) for c in cs]),
                                                                       axis=0).max())))
        solid = set(self._solid_faces)
        out = []
        for e in sorted(near - {tag, opposite}):
            if e not in solid:
                continue
            k = int(np.argmax(np.abs(n)))
            if abs(n[k]) > 0.999:                            # (quick: the face's box along an axis-aligned normal)
                bb = np.asarray(gmsh.model.getBoundingBox(2, e), float)
                d0 = (np.array([bb[k], bb[k + 3]]) - c0[k]) * np.sign(n[k])
                if d0.min() < -0.2 or d0.max() > t_mm + 0.2:
                    continue
            X = self._face_samples(e)
            if not len(X):
                continue
            d = (X - c0) @ n
            if d.min() < -0.2 or d.max() > t_mm + 0.2:
                continue                                     # out of the plate's thickness: a wall it meets
            least, most = self._normal_along(e, n)
            if least > 0.98:                                 # B-386: parallel to the plate, a face beside it (the
                continue                                     # one an ignored brace next to it left): not an edge
            shared = [abs(int(c)) for _, c in gmsh.model.getBoundary([(2, e)], oriented=False)]
            if not outline & set(shared) or most < 0.02:     # a hole's wall, or a side square to the plate (B-386:
                out.append(dict(face=e, box=None, volume=0.0))   # Skhorn's 254 mm radius outline): in the extrusion
                continue
            S = np.vstack([self._curve_points(c, 8) for c in shared if c in outline] or [X])
            u = S[-1] - S[0] if len(S) > 1 else _perp(n)
            u = u - (u @ n) * n
            if np.linalg.norm(u) < 1e-6:
                u = _perp(n)
            u = u / np.linalg.norm(u)
            w = np.cross(n, u)
            q = np.c_[(X - c0) @ u, (X - c0) @ w]
            lo_, hi_ = q.min(axis=0), q.max(axis=0)
            box = dict(origin=c0, u=u, w=w, n=n, lo=np.r_[lo_, 0.0], hi=np.r_[hi_, t_mm])
            ext = hi_ - lo_
            typ = gmsh.model.getType(2, e)
            fill = np.pi / 4 if typ == "Cylinder" else 0.5   # a half-round end fills pi/4 of its box, a slope half
            # B-386: a box under 1 mm across is a sliver where the plate meets a curved wall (Skhorn's 0.08 mm one
            # nicked the wall, and gmsh could not mesh it): part of the plate, no cut (ext in mm)
            big = ext.min() > 1.0
            vol = float(fill * ext.prod() * t_mm) * MM ** 3 if big else 0.0
            out.append(dict(face=e, box=box if big else None, volume=vol))
        return out

    def detect_braces(self, min_area: float = 0.002) -> list[dict]:
        """Plate-like parts across the air: an axis-aligned planar face of at least `min_area`, not on the outer
        envelope, a parallel face 3-60 mm behind it, and openings (lightening holes) in it. One entry per plate.
        A plate without openings is not reported: it may be a divider (removing it would join two paths)."""
        b = self.bbox_mm
        out, seen = [], set()
        slabs = []                                           # [(axis, lo, hi, box of both faces, index in out or None)]
        for t in self._solid_faces:
            if t in seen or gmsh.model.getType(2, t) != "Plane":
                continue
            f = self.face(t)
            k = int(np.argmax(np.abs(f.normal)))
            if f.area < min_area or abs(f.normal[k]) < 0.999:
                continue
            if _in_slab(slabs, k, f) is not None:
                continue                                     # a piece of a plate found already (P16: a baffle's
            pl = self.plate(t, edges=False)                  # underside split by a divider glued under it)
            if pl is None or pl["holes"] == 0:
                continue
            far = (f.centre - pl["normal"] * pl["thickness"])[k] / MM
            if min(abs(f.centre[k] / MM - b[k]), abs(f.centre[k] / MM - b[k + 3]), abs(far - b[k]), abs(far - b[k + 3])) < 1.0:
                continue                                     # an outer panel
            g = self.face(pl["opposite"])
            if g.area > f.area:                              # this face a piece of a split side: the plate from its
                po = self.plate(pl["opposite"], edges=False)   # other side, one face with all the openings
                if po is not None and po["holes"] > pl["holes"] and po["area"] > pl["area"] + 1e-9 \
                        and abs(po["thickness"] - pl["thickness"]) < 1e-4:   # the same slab, seen from there
                    t, f, pl = pl["opposite"], g, po
            seen.update((t, pl["opposite"]))
            slab = _slab(k, f, pl, self.face(pl["opposite"]).bbox)
            if _same_slab(slabs, slab):                      # B-381: the plate seen again from its other side
                continue                                     # (Portable 1's central brace: a notch wall 0.3 mm
            if self._outer_side(t, pl):                      # inside its face taken for the opposite face)
                slabs.append((*slab, None))                  # outside air on one side (a chamber's end wall with a
                continue                                     # duct through it): a wall, not a brace
            slabs.append((*slab, len(out)))
            out.append(pl)
        return out

    def _outer_side(self, tag: int, pl: dict, n_uv: int = 11) -> bool:
        """True when one side of the plate faces the outside: from points 1.5 mm off that face, most lines in the
        plate's plane leave the model's box without meeting the solid in two directions or more. A brace has the
        enclosure's walls round it on both sides (a line towards a mouth escapes in one direction only)."""
        b = self.bbox_mm
        n = np.asarray(pl["normal"], float)
        k = int(np.argmax(np.abs(n)))
        lat = [s * np.eye(3)[j] for j in range(3) if j != k for s in (1.0, -1.0)]
        u0, v0 = gmsh.model.getParametrizationBounds(2, tag)
        uv = [(u, v) for u in np.linspace(u0[0], v0[0], n_uv + 2)[1:-1] for v in np.linspace(u0[1], v0[1], n_uv + 2)[1:-1]]
        pts = []
        for u, v in uv:
            if gmsh.model.isInside(2, tag, [u, v], parametric=True) > 0:
                pts.append(np.asarray(gmsh.model.getValue(2, tag, [u, v]), float))
        if not pts:
            return False
        if getattr(self, "_ray_tris", None) is None:     # the solid's surface, for casting lines (m)
            keep = {k: gmsh.option.getNumber(k) for k in ("Mesh.MeshSizeMax", "Mesh.MeshSizeMin", "Mesh.MeshSizeFromCurvature")}
            try:
                d_ = self.display_mesh(h=float(np.linalg.norm(b[3:] - b[:3])) * MM / 25, curvature=12)
            finally:
                for k_, v_ in keep.items():               # leave the mesh settings as they were
                    gmsh.option.setNumber(k_, v_)
            self._ray_tris = d_["points"][d_["triangles"]]

        def escapes(p, d):
            return not self._line_hits(p * MM, int(np.argmax(np.abs(d))), float(np.sign(d.max() + d.min())))

        def outer_point(p):
            got = 0
            for i, d in enumerate(lat):
                got += escapes(p, d)
                if got >= 2:
                    return True
                if got + len(lat) - 1 - i < 2:
                    return False
            return False

        t_mm = pl["thickness"] / MM
        for off in (n * 1.5, -n * (t_mm + 1.5)):            # this face's side, the opposite face's side
            probe = [p + off for p in pts]                  # a point inside the solid meets its surface: not out
            if len(probe) < 3:
                continue
            need, out_, left = 0.5 * len(probe), 0, len(probe)
            for p in probe:
                out_ += outer_point(p)
                left -= 1
                if out_ >= need:
                    return True
                if out_ + left < need:
                    break
        return False

    def _line_hits(self, p, j: int, sgn: float) -> bool:
        """True when the half-line from p (m) along axis j (direction sgn) meets the solid's surface triangles."""
        T = self._ray_tris
        a, c = [k for k in range(3) if k != j]
        if getattr(self, "_ray_box", None) is None or len(self._ray_box[0]) != len(T):
            self._ray_box = (T.min(axis=1), T.max(axis=1))
        lo, hi = self._ray_box
        m = (lo[:, a] <= p[a]) & (hi[:, a] >= p[a]) & (lo[:, c] <= p[c]) & (hi[:, c] >= p[c])
        m &= (hi[:, j] > p[j]) if sgn > 0 else (lo[:, j] < p[j])
        if not m.any():
            return False
        t = T[m]
        x0, y0 = t[:, 0, a], t[:, 0, c]
        x1, y1 = t[:, 1, a] - x0, t[:, 1, c] - y0
        x2, y2 = t[:, 2, a] - x0, t[:, 2, c] - y0
        det = x1 * y2 - x2 * y1
        ok = np.abs(det) > 1e-14                         # a triangle seen edge-on is met by its neighbours
        px, py = p[a] - x0, p[c] - y0
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (px * y2 - x2 * py) / det
            v = (x1 * py - px * y1) / det
        ins = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
        q = t[:, 0, j] + u * (t[:, 1, j] - t[:, 0, j]) + v * (t[:, 2, j] - t[:, 0, j])
        return bool(np.any(ins & (sgn * (q - p[j]) > 1e-6)))

    def find_solid_face(self, centre, area: float, tol: float = 1e-3) -> int:
        """Face of the solid (before the air is made) by centre (m) and area (m^2)."""
        best = None
        for t in self._solid_faces:
            f = self.face(t)
            d = np.linalg.norm(f.centre - np.asarray(centre, float))
            if abs(f.area - area) <= 1e-4 * max(area, 1e-12) and (best is None or d < best[0]):
                best = (d, t)
        if best is None or best[0] > tol:
            raise LookupError("plate face not found")
        return best[1]

    def remove_plate(self, pl: dict) -> float:
        """Fill a plate with air: the solid between its face and the face behind it is removed. Returns m^3."""
        o = self.occ
        vec = -np.asarray(pl["normal"], float) * pl["thickness"] / MM
        ent = o.extrude([(2, pl["face"])], *vec)
        vol = [t for d, t in ent if d == 3]
        for bx in pl.get("edge_boxes") or []:               # the edge faces past the outline: a rounded end (B-351)
            ext = np.asarray(bx["hi"], float) - np.asarray(bx["lo"], float)
            k = o.addBox(*bx["lo"], *ext)
            R = np.c_[bx["u"], bx["w"], bx["n"]]
            o.affineTransform([(3, k)], list(np.c_[R, np.asarray(bx["origin"], float)].ravel()))
            vol.append(k)
        o.synchronize()
        before = sum(o.getMass(3, v) for v in self.solids)
        out, _ = o.cut([(3, v) for v in self.solids], [(3, v) for v in vol], removeObject=True, removeTool=True)
        o.synchronize()
        self.solids = [t for d, t in out if d == 3]
        self._ray_tris = None
        self._solid_faces = sorted({abs(t) for v in self.solids for _, t in gmsh.model.getBoundary([(3, v)], oriented=False)})
        return (before - sum(o.getMass(3, v) for v in self.solids)) * MM ** 3

    def make_air(self, margin: float = 0.0) -> list[int]:
        """Air = box around the solid (grown by `margin` metres) minus the solid. Returns air volume tags."""
        o = self.occ
        b = self.bbox_mm
        if not hasattr(self, "skin"):
            self.make_skin()
        m = margin / MM
        env = o.addBox(b[0] - m, b[1] - m, b[2] - m, b[3] - b[0] + 2 * m, b[4] - b[1] + 2 * m, b[5] - b[2] + 2 * m)
        air, _ = o.cut([(3, env)], [(3, s) for s in self.solids], removeObject=True, removeTool=True)
        o.synchronize()
        self.air = [t for d, t in air if d == 3]
        self.envelope_mm = np.array([b[0] - m, b[1] - m, b[2] - m, b[3] + m, b[4] + m, b[5] + m])
        self.margin = margin
        self._outer_openings = None
        return self.air

    def make_skin(self) -> dict:
        """The solid's surface as triangles (self.skin), for the ray tests. Returns {"skin", "healed"}: healed when the
        mesher could not close a face and the solids were healed first (heal_solids), which a reuse of the skin must
        repeat. A build keeps it per STEP and braces (definition._Probes)."""
        b = self.bbox_mm
        h = float(np.linalg.norm(b[3:] - b[:3])) * MM / 25
        healed = False
        try:
            d = self.display_mesh(h=h, curvature=12)
        except Exception:                                # noqa: BLE001 - a face the mesher cannot close (a plate
            gmsh.model.mesh.clear()                      # filled with air on an assembly's joined panels): healed
            self.heal_solids()
            healed = True
            d = self.display_mesh(h=h, curvature=12)
        self.skin = d["points"][d["triangles"]]           # (n, 3, 3) triangles of the solid's surface, m
        return dict(skin=self.skin, healed=healed)

    def heal_solids(self) -> None:
        o = self.occ
        o.healShapes([(3, t) for t in self.solids], tolerance=1e-3, fixDegenerated=True, fixSmallEdges=True,
                     fixSmallFaces=True, sewFaces=True, makeSolids=True)
        o.synchronize()
        self.solids = [t for _, t in gmsh.model.getEntities(3)]

    def default_margin(self) -> float:
        """Surrounding air for the model check: 20 % of the model diagonal, at least 50 mm (m)."""
        return max(0.2 * float(np.linalg.norm(self.bbox_mm[3:] - self.bbox_mm[:3])) * MM, 0.05)

    def is_exterior(self, vol: int) -> bool:
        """True for the air region reaching the surrounding box (the outside world)."""
        b = np.array(self.occ.getBoundingBox(3, vol))
        return bool(np.all(np.abs(b - self.envelope_mm) < 0.5))

    def volume(self, tag: int) -> float:
        return self.occ.getMass(3, tag) * MM ** 3

    def boundary_faces(self, vol: int) -> list[int]:
        return [abs(t) for _, t in gmsh.model.getBoundary([(3, vol)], oriented=False)]

    def openings(self) -> list[Opening]:
        """Air faces lying on the envelope (flush-envelope air, margin 0): every one is an opening."""
        env = self.envelope_mm
        out = []
        for v in self.air:
            for t in self.boundary_faces(v):
                f = self.face(t)
                if f.type != "Plane":
                    continue
                for k in range(3):
                    for side, val in ((-1, env[k]), (1, env[k + 3])):
                        if abs(f.bbox[k] / MM - val) < TOL and abs(f.bbox[k + 3] / MM - val) < TOL:
                            if self._covers_envelope_face(f, k):
                                continue
                            n = np.zeros(3)
                            n[k] = side
                            out.append(Opening(t, f.area, f.centre, n, *self._shape(t, f, k), region=v))
        return out

    def model_check(self, sliver_volume: float = 1e-5) -> dict:
        """Air check with surrounding air (call after make_air(margin > 0)).

        Regions: the exterior (reaches the surrounding box) and every enclosed air space.  Openings: holes in
        faces bordering the exterior that lead into the model (a hole filled by another coplanar face, such
        as a port tube's end ring, is not an opening).  Slivers are regions below `sliver_volume` (0.01 L),
        typically from touching or nearly touching faces; sealed cavities have no opening at all.
        """
        failed = ""
        try:
            ops = self.find_openings()
        except Exception as ex:                          # noqa: BLE001 - B-184: a plugged hole crashed the check
            ops, failed = [], f"{type(ex).__name__}: {ex}"
        self._outer_openings = ops                       # where section pieces stop (B-134)
        regions = []
        for v in self.air:
            ext = self.is_exterior(v)
            vol = self.volume(v)
            mine = [o for o in ops if o.region == v]
            regions.append(dict(tag=v, volume=vol, exterior=ext, openings=len(mine),
                                sliver=(not ext) and vol < sliver_volume,
                                sealed=(not ext) and vol >= sliver_volume and not mine))
        regions.sort(key=lambda r: (not r["exterior"], -r["volume"]))
        warnings = []
        sl = [r for r in regions if r["sliver"]]
        if sl:
            warnings.append(f"{len(sl)} tiny sealed {'gap' if len(sl) == 1 else 'gaps'} below {sliver_volume * 1e3:g} L, "
                            f"the largest {max(r['volume'] for r in sl) * 1e6:.2f} cm\u00b3. Faces touch or nearly "
                            "touch there")
        for r in regions:
            if r["sealed"]:
                warnings.append(f"sealed air cavity of {r['volume'] * 1e3:.2f} L with no opening. It may be a closed "
                                "box, a brace void or a modelling gap")
        gaps = self.near_contacts([r["tag"] for r in regions if not r["sliver"]])
        for d_mm, at, _mid in gaps:                     # (definition.construct names the side once the spaces are
            warnings.append(gap_text(d_mm, at))          # known: inside air faces, or the outside, B-071)
        if not ops and not any(not r["exterior"] for r in regions):
            warnings.append("no openings were found, but the inside air reaches the outside. Its openings are not "
                            "holes in flat outer faces, such as a tunnel open at both ends or a slanted mouth. Close "
                            "each one with a boundary by Geometry: an edge loop on its rim or a plane across it")
        elif not ops:
            warnings.append("no openings found. The air inside is not connected to the outside")
        if failed:
            warnings.append("the opening check failed. Close each opening with Geometry: an edge loop on its rim or a "
                            f"plane across it. Reason: {failed}")
        small = [o for o in ops if o.area < SMALL_OPENING]
        if small:                                        # B-184: TH2's 142 screw holes joined its line to the outside
            d = 2 * np.sqrt(max(o.area for o in small) / np.pi) / MM
            warnings.append(f"{len(small)} small {'opening joins' if len(small) == 1 else 'openings join'} the air "
                            f"inside to the outside, up to {d:.0f} mm across, such as screw holes. Close them in the "
                            "CAD model, or each with the Cap tool")
        infos = []
        if ops and not any(not r["exterior"] for r in regions):   # B-197: the advice also once one opening is found
            infos.append("Openings that are not holes in flat outer faces are not listed, such as one at the back of "
                         "a recess. Close each with Geometry: an edge loop on its rim or a plane across it")
        inner = sum(r["volume"] for r in regions if not r["exterior"])
        return dict(regions=regions, openings=ops, warnings=warnings, enclosed=inner, gaps=gaps, infos=infos)

    GAP_MM = 2.0                     # B-197: a 1.5 mm slit in a STEP joined three chambers into one (0.2 mm before)

    def near_contacts(self, vols, gap_mm: float | None = None, angle_deg: float = 1.0) -> list[tuple]:
        """Thin gaps in the air (B5): pairs of flat walls of one air space, parallel within `angle_deg`, whose planes
        are 1 um to `gap_mm` apart where they overlap (TH2's sketch: a panel's foot 0.025 mm off the baffle). The
        mesher reports such walls as overlapping facets. Returns (gap mm, point mm on the smaller face, point mm in
        the gap's air half-way between the faces) per gap, widest first. gap_mm: GAP_MM unless given."""
        gap_mm = self.GAP_MM if gap_mm is None else gap_mm
        out = []
        cos = np.cos(np.radians(angle_deg))
        for v in vols:
            fs = [self.face(f) for f in self.boundary_faces(v) if gmsh.model.getType(2, f) == "Plane"]
            if len(fs) < 2:
                continue
            N = np.array([f.normal / np.linalg.norm(f.normal) for f in fs])
            C = np.array([f.centre for f in fs])
            B = np.array([f.bbox for f in fs])
            A = np.array([f.area for f in fs])
            I, J = np.triu_indices(len(fs), 1)
            par = np.abs(np.einsum("ij,ij->i", N[I], N[J])) >= cos
            I, J = I[par], J[par]
            ov = np.minimum(B[I, 3:], B[J, 3:]) - np.maximum(B[I, :3], B[J, :3])
            ok = np.all(ov > -(gap_mm * MM + 1e-6), axis=1) & (np.sum(ov > 1e-3, axis=1) >= 2)   # overlap of some area
            #                                     (m; across the gap the boxes lie its width apart: B-197)
            I, J = I[ok], J[ok]
            small, big = np.where(A[I] < A[J], I, J), np.where(A[I] < A[J], J, I)
            ds = np.einsum("ij,ij->i", C[small] - C[big], N[big])          # signed (m)
            d = np.abs(ds) / MM
            out += [(float(d[k]), C[small[k]] / MM, (C[small[k]] - N[big[k]] * ds[k] / 2) / MM)
                    for k in np.nonzero((d > 1e-3) & (d < gap_mm))[0]
                    if not self._step(v, fs[small[k]].tag, N[big[k]] * np.sign(ds[k]))]
        return sorted(out, key=lambda t: -t[0])

    def _step(self, vol: int, tag: int, away, n_uv: int = 5) -> bool:
        """B-382: the smaller face of a near pair is a step, not a gap wall: behind it, on the side away from the
        larger face, lies the same air. Both faces then face the same way with nothing between them to close.
        Portable 1: the glue between two crossing braces ends 1.92 mm past the brace it meets, a step 1.2 mm high in
        the slot's round end. Probed at points inside the face, 0.2 mm off it."""
        lo, hi = gmsh.model.getParametrizationBounds(2, tag)
        uv = [(u, w) for u in np.linspace(lo[0], hi[0], n_uv + 2)[1:-1] for w in np.linspace(lo[1], hi[1], n_uv + 2)[1:-1]]
        pts = [np.asarray(gmsh.model.getValue(2, tag, [u, w]), float) for u, w in uv
               if gmsh.model.isInside(2, tag, [u, w], parametric=True) > 0]
        off = np.asarray(away, float) / np.linalg.norm(away) * 0.2
        return bool(pts) and all(gmsh.model.isInside(3, vol, [float(x) for x in p + off]) > 0 for p in pts)

    def find_openings(self) -> list[Opening]:
        """Holes in faces bordering the exterior that lead into the model."""
        o = self.occ
        out, seen = [], set()
        ext = [v for v in self.air if self.is_exterior(v)]
        faces = sorted({f for v in ext for f in self.boundary_faces(v)})
        # orientation of each exterior-air face: +1 if the face normal points out of the air (into the solid)
        osign = {}
        for v in ext:
            for _, t in gmsh.model.getBoundary([(3, v)], oriented=True):
                osign[abs(t)] = 1 if t > 0 else -1
        planes = {f: self.face(f) for f in faces if gmsh.model.getType(2, f) == "Plane"}
        for v in self.air:
            for f in self.boundary_faces(v):
                if f not in planes and gmsh.model.getType(2, f) == "Plane":
                    planes[f] = self.face(f)
        loops_of, ordered = {}, {}
        for f in planes:
            _, loops = o.getCurveLoops(f)
            loops_of[f] = [tuple(sorted(abs(int(x)) for x in lp)) for lp in loops]
            ordered[f] = [[int(x) for x in lp] for lp in loops]
        for f in faces:
            if f not in planes or len(loops_of[f]) < 2:
                continue
            fc = planes[f]
            ext_l = [np.ptp(np.vstack([self._curve_points(x, 8) for x in lp]), axis=0).max() for lp in loops_of[f]]
            outer = int(np.argmax(ext_l))
            for i, lp in enumerate(loops_of[f]):
                if i == outer or lp in seen:
                    continue
                # filled by another coplanar face (e.g. a port tube's end ring)? then it is not an opening
                filled = any(g != f and abs(abs(planes[g].normal @ fc.normal) - 1) < 1e-6
                             and lp == loops_of[g][int(np.argmax([np.ptp(np.vstack([self._curve_points(x, 8) for x in q]), axis=0).max()
                                                                  for q in loops_of[g]]))]
                             for g in planes)
                if filled:
                    continue
                seen.add(lp)
                P = np.vstack([self._curve_points(x, 32) for x in lp]) * MM
                try:
                    tmp = o.addPlaneSurface([o.addCurveLoop([abs(x) for x in ordered[f][i]])])
                except Exception:                                    # noqa: BLE001 - loop gmsh cannot rebuild
                    continue
                o.synchronize()
                area = o.getMass(2, tmp) * MM ** 2
                ctr = np.array(o.getCenterOfMass(2, tmp)) * MM
                hb = np.array(o.getBoundingBox(2, tmp)) * MM
                o.remove([(2, tmp)], recursive=False)
                o.synchronize()
                n = fc.normal / np.linalg.norm(fc.normal)
                # partly covered by coplanar faces of other bodies (B1: a multi-body STEP whose end panel's outer face
                # fills part of the mouth's hole in the big face): the open part is what is left
                cov = [g for g, pg in planes.items() if g != f and abs(abs(pg.normal @ n) - 1) < 1e-6
                       and abs((pg.centre - ctr) @ n) < 1e-6 and pg.area < 0.95 * area
                       and np.all(pg.bbox[:3] >= hb[:3] - 1e-6) and np.all(pg.bbox[3:] <= hb[3:] + 1e-6)]
                partial = False
                outline = self._loop_points([abs(x) for x in ordered[f][i]]) * MM
                covers = ()
                if cov:
                    a_c = sum(planes[g].area for g in cov)
                    if a_c > 1e-3 * area:
                        ctr = (area * ctr - sum(planes[g].area * planes[g].centre for g in cov)) / (area - a_c)
                        area, partial = area - a_c, True
                        covers = tuple(self._loop_points(max(loops_of[g], key=lambda q: np.ptp(
                            np.vstack([self._curve_points(x, 8) for x in q]), axis=0).max())) * MM for g in cov)
                # an opening faces the outside world: a ray from its centre escapes on exactly one side
                esc_p, esc_m = not self.ray_hits(ctr + n * 1e-4, n), not self.ray_hits(ctr - n * 1e-4, -n)
                if esc_p == esc_m:
                    continue
                if esc_m:
                    n = -n
                # ... from the outside of the model: a hole in an internal plate (a perforated brace) that only sees
                # out through a mouth further on is not an opening
                bb = self.bbox_mm * MM
                k0 = int(np.argmax(np.abs(n)))
                if (bb[k0 + 3] - ctr[k0] if n[k0] > 0 else ctr[k0] - bb[k0]) > 0.1:
                    continue
                inside = self.region_at(ctr - n * 0.002)
                if inside is None:
                    continue
                types = {gmsh.model.getType(1, x) for x in lp}
                ext3 = np.ptp(P, axis=0)
                k = int(np.argmax(np.abs(n)))
                dims = [ext3[i] for i in range(3) if i != k]
                if types <= {"Circle", "Ellipse"}:
                    dia = 2 * np.sqrt(area / np.pi)
                    shape, size = f"circular \u00d8{dia * 1e3:.1f} mm", (dia,)
                elif types == {"Line"} and len(lp) == 4 and abs(dims[0] * dims[1] - area) < 1e-6 * max(area, 1e-9) + 1e-9:
                    shape, size = f"rectangular {dims[0] * 1e3:.1f} x {dims[1] * 1e3:.1f} mm", (dims[0], dims[1])
                else:
                    shape, size = f"other ({len(lp)} edges)", tuple(dims)
                rim = self._curve_points(lp[0], 3)[1] * MM
                if partial:
                    shape = f"{shape}, partly closed by a coplanar face"
                out.append(Opening(f, area, ctr, n, shape, size, region=inside, rim=rim, partial=partial,
                                   outline=outline, covers=covers))
        out += self._faceted_openings(faces, loops_of)
        # keep the outermost of openings lined up along one axis (both ends of a tunnel or a port tube)
        keep = []
        for a in out:
            ra = np.sqrt(a.area / np.pi)
            hidden = False
            for b in out:
                if b is a or abs(abs(a.normal @ b.normal) - 1) > 1e-6:
                    continue
                t = (b.centre - a.centre) @ a.normal
                if t > 1e-6 and np.linalg.norm((b.centre - a.centre) - t * a.normal) < 0.5 * min(ra, np.sqrt(b.area / np.pi)):
                    hidden = True
                    break
            if not hidden:
                keep.append(a)
        return keep

    def _faceted_openings(self, faces, loops_of, flat: float = 0.002) -> list[Opening]:
        """B-197: cut-outs through a faceted outer panel (bore_rim, B-196). The rim is one arc per strip on the strips'
        outer loops, so no face holds it as a hole and the hole search above misses it (TL5's driver
        cut-out). Each bore rim on a flat face of the exterior air, flat within `flat` of its size, that faces the
        outside as a hole does: an opening, its rim a point on the clicked arc's chain."""
        o = self.occ
        inner = set()                                    # rims the hole search takes: inner loops of flat faces
        for lps in loops_of.values():
            if len(lps) > 1:
                ext = [np.ptp(np.vstack([self._curve_points(x, 8) for x in lp]), axis=0).max() for lp in lps]
                inner |= {x for i, lp in enumerate(lps) if i != int(np.argmax(ext)) for x in lp}
        out, done = [], set()
        for f in faces:
            if gmsh.model.getType(2, f) != "Plane":
                continue
            for _, c in gmsh.model.getBoundary([(2, f)], oriented=False):
                c = abs(int(c))
                if c in done or c in inner or gmsh.model.getType(1, c) == "Line":
                    continue
                loop = self.bore_rim(c)
                if not loop:
                    continue
                done |= set(loop)
                P = np.vstack([self._curve_points(x, 16) for x in loop])
                Q = P - P.mean(0)
                n = np.linalg.svd(Q, full_matrices=False)[2][2]
                if np.abs(Q @ n).max() > max(0.05, flat * np.ptp(P, axis=0).max()):
                    continue
                try:
                    w = o.addCurveLoop(loop)
                    try:
                        tmp = o.addPlaneSurface([w])
                    except Exception:                    # noqa: BLE001 - not flat to OCC's tolerance
                        tmp = o.addSurfaceFilling(w)
                except Exception:                        # noqa: BLE001 - the edges do not close a face
                    continue
                o.synchronize()
                area = o.getMass(2, tmp) * MM ** 2
                ctr = np.array(o.getCenterOfMass(2, tmp)) * MM
                o.remove([(2, tmp)], recursive=False)
                o.synchronize()
                esc_p, esc_m = not self.ray_hits(ctr + n * 1e-4, n), not self.ray_hits(ctr - n * 1e-4, -n)
                if esc_p == esc_m:
                    continue
                if esc_m:
                    n = -n
                bb = self.bbox_mm * MM
                k0 = int(np.argmax(np.abs(n)))
                if (bb[k0 + 3] - ctr[k0] if n[k0] > 0 else ctr[k0] - bb[k0]) > 0.1:
                    continue
                inside = self.region_at(ctr - n * 0.002)
                if inside is None:
                    continue
                cc, _, r = _fit_circle(P / 1e3)
                rr = np.linalg.norm(P / 1e3 - cc, axis=1)
                if np.ptp(rr) < 0.01 * r:
                    dia = 2 * np.sqrt(area / np.pi)
                    shape, size = f"circular Ø{dia * 1e3:.1f} mm", (dia,)
                else:
                    ext3 = np.ptp(P, axis=0) * MM
                    shape, size = f"other ({len(loop)} edges)", tuple(np.sort(ext3)[1:][::-1])
                rim = self._curve_points(c, 3)[1] * MM
                out.append(Opening(f, area, ctr, n, shape, size, region=inside, rim=rim,
                                   outline=self._loop_points(loop) * MM))
        return out

    def ray_hits(self, origin, direction) -> bool:
        """Does a ray (m) hit the solid's surface? Moller-Trumbore against the skin triangulation."""
        T = self.skin
        o = np.asarray(origin, float)
        d = np.asarray(direction, float) / np.linalg.norm(direction)
        e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
        p = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, p)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = o - T[:, 0]
        u = np.einsum("ij,ij->i", tv, p) * inv
        q = np.cross(tv, e1)
        v = (q @ d) * inv
        t = np.einsum("ij,ij->i", e2, q) * inv
        return bool(np.any(ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-6)))

    def _covers_envelope_face(self, f: Face, k: int) -> bool:
        env = self.envelope_mm
        full = np.prod([env[i + 3] - env[i] for i in range(3) if i != k]) * MM ** 2
        return abs(f.area - full) < 1e-9

    def _shape(self, tag: int, f: Face, k: int):
        curves = [abs(c) for _, c in gmsh.model.getBoundary([(2, tag)], oriented=False)]
        types = {gmsh.model.getType(1, c) for c in curves}
        ext = [(f.bbox[i + 3] - f.bbox[i]) for i in range(3) if i != k]
        if types <= {"Circle", "Ellipse"}:
            d = ext[0]
            return f"circular Ø{d / MM:.1f} mm", (d,)
        if types == {"Line"} and len(curves) == 4 and abs(ext[0] * ext[1] - f.area) < 1e-9:
            return f"rectangular {ext[0] / MM:.1f} x {ext[1] / MM:.1f} mm", (ext[0], ext[1])
        return f"other shape with {len(curves)} edges", tuple(ext)

    def subtract_cylinder(self, centre, axis, radius: float, length: float):
        """Remove a cylinder (e.g. a driver motor proxy) from the air. Arguments in m."""
        o = self.occ
        c = np.asarray(centre) / MM
        a = np.asarray(axis, float)
        a = a / np.linalg.norm(a) * length / MM
        cyl = o.addCylinder(*c, *a, radius / MM)
        before = sum(self.volume(v) for v in self.air)
        new, _ = o.cut([(3, v) for v in self.air], [(3, cyl)], removeObject=True, removeTool=True)
        o.synchronize()
        self.air = [t for d, t in new if d == 3]
        removed = before - sum(self.volume(v) for v in self.air)       # the air it removed (m^3)
        self.bodies = list(getattr(self, "bodies", None) or []) + [dict(
            start=[float(x) for x in centre], axis=[float(x) for x in np.asarray(axis, float) / np.linalg.norm(axis)],
            radius=float(radius), length=float(length), removed=float(removed))]
        return removed

    # ---- caps -----------------------------------------------------------------------------
    def _loop_points(self, curves, n: int = 24):
        """Points (mm) around a closed loop of curves, in order: each curve sampled (a straight edge by its ends) and
        chained end to start, whichever way it runs."""
        segs = [self._curve_points(c, 2 if gmsh.model.getType(1, c) == "Line" else n) for c in curves]
        if not segs:
            return np.zeros((0, 3))
        out, left = [segs[0]], segs[1:]
        while left:
            end = out[-1][-1]
            j = min(range(len(left)), key=lambda k: min(np.linalg.norm(left[k][0] - end), np.linalg.norm(left[k][-1] - end)))
            q = left.pop(j)
            out.append(q if np.linalg.norm(q[0] - end) <= np.linalg.norm(q[-1] - end) else q[::-1])
        return np.vstack([q[:-1] for q in out])

    def _curve_points(self, c: int, n: int = 24):
        lo, hi = gmsh.model.getParametrizationBounds(1, c)
        u = np.linspace(lo[0], hi[0], n)
        return np.array(gmsh.model.getValue(1, c, u)).reshape(-1, 3)

    def _curve_distance(self, c: int, p) -> float:
        """Distance (mm) from a point (mm) to a curve: the exact closest point, not the nearest sample (the samples
        of an 18" rim are 21 mm apart, so a click right on it could read 10 mm away)."""
        try:
            q = np.array(gmsh.model.getClosestPoint(1, c, list(p))[0])
            return float(np.linalg.norm(q - p))
        except Exception:                                    # degenerate curve: fall back to samples
            return float(np.min(np.linalg.norm(self._curve_points(c, 64) - p, axis=1)))

    def cap_from_rim(self, name: str, click) -> Cap:
        """Click near a circular rim: take the nearest edge, fit its circle and collect every edge on it."""
        click = np.asarray(click, float) / MM
        curves = [c for _, c in gmsh.model.getEntities(1)]
        dist = [self._curve_distance(c, click) for c in curves]
        c0 = curves[int(np.argmin(dist))]
        ctr, nrm, r = _fit_circle(self._curve_points(c0, 48))
        loop = []
        for c in curves:
            P = self._curve_points(c)
            if np.all(np.abs((P - ctr) @ nrm) < 1e-4) and np.all(np.abs(np.linalg.norm(P - ctr, axis=1) - r) < 1e-4):
                loop.append(c)
        o = self.occ
        s = o.addPlaneSurface([o.addCurveLoop(loop)])
        o.synchronize()
        cap = Cap(name, s, ctr * MM, nrm, o.getMass(2, s) * MM ** 2, dict(radius=r * MM, edges=loop, method="rim"))
        self.caps[name] = cap
        return cap

    def nearest_curve(self, point) -> tuple[int, float]:
        """B-rep curve of the current model closest to a point (m); returns (tag, distance in m)."""
        return self.nearest_curves(point)[0]

    def nearest_curves(self, point, tie: float = 0.0005) -> list[tuple[int, float]]:
        """Curves closest to a point (m), nearest first: every curve within `tie` (m) of the nearest one.
        A point on a corner is equally close to all the edges meeting there."""
        p = np.asarray(point, float) / MM
        d = [(c, self._curve_distance(c, p) * MM) for _, c in gmsh.model.getEntities(1) if not is_seam(c)]
        d.sort(key=lambda t: t[1])
        return [t for t in d if t[1] <= d[0][1] + tie]

    def cap_from_edge(self, name: str, point, max_distance: float = 0.010) -> Cap:
        """Cap bounded by the closed edge loop through the edge nearest the clicked point.

        1. an inner wire (hole) of a planar air face containing that edge (port tube ends, cut-outs);
        2. an envelope opening whose boundary contains the edge (the opening face itself);
        3. all edges lying on the same circle (rims split into several arcs by the CAD system).
        When the point is on a corner, each edge meeting there is tried, nearest first.
        """
        cands = self.nearest_curves(point)
        if cands[0][1] > max_distance:
            raise ValueError(f"no edge within {max_distance * 1e3:.0f} mm of the click. The nearest is "
                             f"{cands[0][1] * 1e3:.1f} mm away")
        for c, _ in cands:
            cap = self._loop_through(name, c)
            if cap is not None:
                return cap
        if any(self._rim_touches(c) for c, _ in cands):
            raise ValueError("this rim is not a loop of its own. It runs into a part that touches or overlaps it, "
                             "such as a port end against a brace. Move the parts apart in the model, or use a Section "
                             "across the opening")
        raise ValueError("this edge is not part of a closed flat loop. Click an edge on the rim of a cut-out, a port end "
                         "or a mouth")

    def _rim_touches(self, c: int) -> bool:
        """True when the edge lies on a curved rim (an arc) that shares its face's only loop with straight edges of
        another part: the rim is merged with a neighbour's outline."""
        if gmsh.model.getType(1, c) not in ("Circle", "Ellipse", "BSpline"):
            return False
        for f in gmsh.model.getAdjacencies(1, c)[0]:
            if gmsh.model.getType(2, f) != "Plane":
                continue
            _, loops = self.occ.getCurveLoops(f)
            for lp in loops:
                ids = [abs(int(x)) for x in lp]
                if c in ids and any(gmsh.model.getType(1, x) == "Line" for x in ids):
                    return True
        return False

    def _loop_through(self, name: str, c: int) -> Cap | None:
        o = self.occ
        for v in self.air:
            for f in self.boundary_faces(v):
                if gmsh.model.getType(2, f) != "Plane":
                    continue
                _, loops = o.getCurveLoops(f)
                loops = [[abs(int(x)) for x in lp] for lp in loops]
                if len(loops) < 2 or not any(c in lp for lp in loops):
                    continue
                ext = [np.ptp(np.vstack([self._curve_points(x, 8) for x in lp]), axis=0).max() for lp in loops]
                outer = int(np.argmax(ext))
                for i, lp in enumerate(loops):
                    if i != outer and c in lp:
                        return self._cap_from_curves(name, lp, method="edge", source="inner wire of face")
        for op in self.openings():
            if c in [abs(x) for _, x in gmsh.model.getBoundary([(2, op.face)], oriented=False)]:
                cap = self.cap_from_face(name, op.face, normal=op.normal)
                cap.info["source"] = "envelope opening"
                return cap
        P = self._curve_points(c, 48)
        if np.linalg.svd(P - P.mean(0), compute_uv=False)[1] < 1e-3:    # a straight edge lies on no circle
            return None
        ctr, nrm, r = _fit_circle(P)
        loop = []
        for _, x in gmsh.model.getEntities(1):
            Q = self._curve_points(x)
            if np.all(np.abs((Q - ctr) @ nrm) < 1e-4) and np.all(np.abs(np.linalg.norm(Q - ctr, axis=1) - r) < 1e-4):
                loop.append(x)
        try:
            return self._cap_from_curves(name, loop, method="edge", source="circle")
        except Exception:                                 # noqa: BLE001 - the arcs do not close a loop
            pass
        return self._bore_rim_cap(name, c)

    def bore_rim(self, c: int, max_edges: int = 2000) -> list[int] | None:
        """B-196: the rim of a cut-out through a faceted panel, as the edges round its bore. A panel made of narrow
        flat strips, as a STEP from a 3D DXF has it, splits the rim into one arc per strip, each on its strip's outer
        loop, and the strips are 0.02 mm out of one plane: no inner wire and no exact circle holds the rim. The rim is
        the chain of edges where the bore's curved wall meets the panel: from the clicked arc, end to end, along
        edges with the wall on one side only, onto a neighbouring wall face of the same kind where the bore is split.
        None when the edge is no such arc or the chain does not close."""
        if gmsh.model.getType(1, c) == "Line":
            return None
        faces = [int(f) for f in gmsh.model.getAdjacencies(1, c)[0]]
        walls = [f for f in faces if gmsh.model.getType(2, f) != "Plane"]
        if len(faces) != 2 or len(walls) != 1:
            return None
        kind = gmsh.model.getType(2, walls[0])
        wall = {walls[0]}

        def adj(e):
            return [int(f) for f in gmsh.model.getAdjacencies(1, e)[0]]

        def ends(e):
            return [int(t) for _, t in gmsh.model.getBoundary([(1, e)], oriented=False)]

        def on_rim(e):
            fs = adj(e)
            return len(fs) == 2 and sum(f in wall for f in fs) == 1

        vs = ends(c)
        if len(vs) != 2:
            return None
        start, v = vs
        chain, prev = [c], c
        while v != start:
            if len(chain) > max_edges:
                return None
            at = [int(e) for e in gmsh.model.getAdjacencies(0, v)[0]]
            nxt = [e for e in at if e != prev and e not in chain and on_rim(e)]
            if not nxt:                                   # the bore in two halves: its wall goes on past a seam
                grow = {f for e in at for f in adj(e) if f not in wall and gmsh.model.getType(2, f) == kind
                        and any(g in wall for g in adj(e))}
                if not grow:
                    return None
                wall |= grow
                continue
            if len(nxt) > 1:
                return None
            prev = nxt[0]
            chain.append(prev)
            a = ends(prev)
            if len(a) != 2 or v not in a:
                return None
            v = a[1] if a[0] == v else a[0]
        return chain

    def _bore_rim_cap(self, name: str, c: int, flat: float = 0.002) -> Cap | None:
        """The cap on a faceted panel's cut-out rim (bore_rim): a flat face where the rim is flat to OCC's
        tolerance, else a filled face on the same edges. The rim must be flat within `flat` of its size, at least
        0.05 mm: the 0.02 mm of the strips, not a saddle."""
        loop = self.bore_rim(c)
        if not loop:
            return None
        P = np.vstack([self._curve_points(x, 16) for x in loop])
        Q = P - P.mean(0)
        dev = np.abs(Q @ np.linalg.svd(Q, full_matrices=False)[2][2]).max()
        if dev > max(0.05, flat * np.ptp(P, axis=0).max()):
            return None
        try:
            return self._cap_from_curves(name, loop, method="edge", source="bore rim")
        except Exception:                                 # noqa: BLE001 - not flat to OCC's tolerance
            pass
        try:
            return self._cap_from_curves(name, loop, method="edge", source="bore rim", fill=True)
        except Exception:                                 # noqa: BLE001 - the edges do not close a face
            return None

    def _cap_from_curves(self, name, curves, method, source, fill: bool = False):
        """fill: a filled face on the edges where they are not flat to OCC's tolerance (a faceted panel's rim)."""
        o = self.occ
        w = o.addCurveLoop(list(curves))
        s = o.addSurfaceFilling(w) if fill else o.addPlaneSurface([w])
        o.synchronize()
        P = np.vstack([self._curve_points(x, 16) for x in curves])
        ctr = P.mean(0)
        nrm = np.linalg.svd(P - ctr)[2][2]
        k = int(np.argmax(np.abs(nrm)))
        nrm = nrm * np.sign(nrm[k])                       # deterministic sign: dominant component positive
        cap = Cap(name, s, np.array(o.getCenterOfMass(2, s)) * MM, nrm, o.getMass(2, s) * MM ** 2,
                  dict(method=method, source=source, edges=list(curves)))
        self.caps[name] = cap
        return cap

    def cutouts(self, vol: int, skip=(), min_area: float = 2e-3) -> list[tuple[float, np.ndarray]]:
        """Holes through internal walls of one air volume (area m2, centre m), largest first: inner loops of its
        planar faces with air at their centre. `skip`: centres (m) of defined surfaces, not reported."""
        out = []
        for f in self.boundary_faces(vol):
            if gmsh.model.getType(2, f) != "Plane":
                continue
            _, loops = self.occ.getCurveLoops(f)
            loops = [lp for lp in loops if len(lp)]
            if len(loops) < 2:
                continue
            pts = [np.vstack([self._curve_points(abs(int(c)), 16) for c in lp]) * MM for lp in loops]
            outer = int(np.argmax([np.ptp(P, axis=0).max() for P in pts]))
            for i, P in enumerate(pts):
                if i == outer:
                    continue
                try:
                    tmp = self.occ.addPlaneSurface([self.occ.addCurveLoop([abs(int(c)) for c in loops[i]])])
                except Exception:                                    # noqa: BLE001 - loop gmsh cannot rebuild
                    continue
                self.occ.synchronize()
                area = self.occ.getMass(2, tmp) * MM ** 2
                ctr = np.array(self.occ.getCenterOfMass(2, tmp)) * MM
                self.occ.remove([(2, tmp)], recursive=False)
                self.occ.synchronize()
                if area < min_area or self.region_at(ctr) != vol:
                    continue
                if any(np.linalg.norm(ctr - np.asarray(c)) < 0.005 for c in skip):
                    continue
                if any(np.linalg.norm(ctr - c) < np.sqrt(a) for a, c in out):    # the other face of the same wall
                    continue
                out.append((float(area), ctr))
        return sorted(out, key=lambda t: -t[0])

    def region_boundary(self, tag: int, curvature: int = 32, loose: bool = False) -> dict | None:
        """The closed boundary of one air volume as triangles with outward normals (m): its own faces meshed alone
        (the rest of the model hidden), each face's orientation probed 1 mm (then 3 mm) off its largest triangle; a
        face with air on both sides (inside the volume) is left out, its two sides cancel. dict(points, triangles,
        volume) with the mesh's volume (planar faces exact, curved ones the chordal polygon), or None when a face
        could not be meshed or oriented or the volume is off by more than 2 %. The mesh is cleared afterwards.
        loose (B-091): a face whose side the probes cannot tell (a sliver narrower than 1 mm) is left out, its area in
        "loose" (m^2); the volume check still applies. FINAL's mid line: four faces of 0.6-6 mm^2, the volume then
        within 0.015 %."""
        bd = gmsh.model.getBoundary([(3, tag)], oriented=False)
        faces = sorted({abs(int(t)) for d_, t in bd if d_ == 2})
        if not faces:
            return None
        ents = gmsh.model.getEntities()
        lo, hi = (np.array(x) for x in np.split(np.array(gmsh.model.getBoundingBox(3, tag)), 2))
        h = float(np.linalg.norm(hi - lo)) / 8
        try:
            gmsh.option.setNumber("Mesh.MeshOnlyVisible", 1)
            gmsh.model.setVisibility(ents, 0)
            gmsh.model.setVisibility([(2, f) for f in faces], 1, recursive=True)
            gmsh.option.setNumber("Mesh.MeshSizeMax", h)
            gmsh.option.setNumber("Mesh.MeshSizeMin", h / 100)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curvature)
            gmsh.model.mesh.generate(2)
            tags, xyz, _ = gmsh.model.mesh.getNodes()
            xyz = xyz.reshape(-1, 3)
            idx = np.zeros(int(tags.max()) + 1, int)
            idx[tags.astype(int)] = np.arange(len(tags))
            Ts, left = [], 0.0
            for f in faces:
                _, _, en = gmsh.model.mesh.getElements(2, f)
                if not len(en) or not len(en[0]):
                    return None
                T = idx[en[0].astype(int)].reshape(-1, 3)
                P = xyz[T]
                nrm = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
                k = int(np.argmax(np.linalg.norm(nrm, axis=1)))
                c, nn = P[k].mean(axis=0), nrm[k] / np.linalg.norm(nrm[k])
                sign = None
                for e in (1.0, 3.0):                     # mm: off the chord of a curved face's triangle
                    back = gmsh.model.isInside(3, tag, list(c - nn * e)) > 0
                    front = gmsh.model.isInside(3, tag, list(c + nn * e)) > 0
                    if back != front:
                        sign = 1 if back else -1
                        break
                    if back and front:
                        sign = 0                         # air on both sides: a face inside the volume
                        break
                if sign is None and loose:
                    left += float(np.linalg.norm(nrm, axis=1).sum()) / 2 * MM ** 2
                    continue
                if sign is None:
                    return None
                if sign:
                    Ts.append(T if sign > 0 else T[:, ::-1])
        finally:
            gmsh.model.mesh.clear()
            gmsh.model.setVisibility(ents, 1)
            gmsh.option.setNumber("Mesh.MeshOnlyVisible", 0)
        T = np.vstack(Ts)
        used = np.unique(T)
        rm = -np.ones(len(xyz), int)
        rm[used] = np.arange(len(used))
        P = xyz[used] * MM
        T = rm[T]
        X = P[T]
        vol = float(np.einsum("ij,ij->i", X[:, 0], np.cross(X[:, 1], X[:, 2])).sum() / 6)
        ref = self.occ.getMass(3, tag) * MM ** 3
        if ref <= 0 or abs(vol / ref - 1) > 0.02:
            return None
        return dict(points=P, triangles=T, volume=vol, **({"loose": left} if left else {}))

    def region_at(self, point) -> int | None:
        """Air volume containing a point (m), or None (solid or outside)."""
        p = list(np.asarray(point, float) / MM)
        for v in self.air:
            if gmsh.model.isInside(3, v, p) > 0:
                return v
        return None

    def air_side(self, tag: int, probe: float = 0.0005) -> tuple[int | None, np.ndarray]:
        """For a face of the model: the air volume it borders and its unit normal pointing into that air
        (probed 0.5 mm off a point in the middle of the face)."""
        lo, hi = gmsh.model.getParametrizationBounds(2, tag)
        uv = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2]
        x = np.array(gmsh.model.getValue(2, tag, uv)) * MM
        n = np.array(gmsh.model.getNormal(tag, uv))
        s = self._air_dir(x, n)
        for s in ((s,) if s else (1, -1)):
            v = self.region_at(x + s * probe * n)
            if v is not None:
                return v, s * n
        return None, n

    def _air_dir(self, x, n) -> int:
        """+1 or -1: the side of a face point x (normal n) where the air is, probed close to the face first
        (AIR_SIDE_STEPS): a 0.5 mm probe through a thin solid lands in the air behind it (VM 21.11: a 0.2 mm cone,
        the driver's sides swapped). 0: air on both sides (a face between two spaces) or none found."""
        for d in AIR_SIDE_STEPS:
            air = [s for s in (1, -1) if self.region_at(x + s * d * n) is not None]
            if len(air) == 1:
                return air[0]
            if len(air) == 2:
                return 0
        return 0

    def faces_side(self, fingerprints: list[dict], probe: float = 0.0005) -> dict:
        """A set of model faces (each {centre, area}) as one side of a solid diaphragm: tags, total area,
        area-weighted centre and normal (into the air), the air volumes they border, and probe points in that
        air 0.5 mm off the faces (they find the air again after later booleans renumber or cut the faces)."""
        tags, vols, probes, A, C, N = [], [], [], 0.0, np.zeros(3), np.zeros(3)
        for fp in fingerprints:
            t = self.find_face(fp["centre"], fp["area"])
            v, n = self.air_side(t)
            f = self.face(t)
            lo, hi = gmsh.model.getParametrizationBounds(2, t)
            for a in (0.25, 0.5, 0.75):
                for b in (0.25, 0.5, 0.75):
                    uv = [lo[0] + a * (hi[0] - lo[0]), lo[1] + b * (hi[1] - lo[1])]
                    if not gmsh.model.isInside(2, t, uv, parametric=True):
                        continue
                    x = np.array(gmsh.model.getValue(2, t, uv)) * MM
                    nn = np.array(gmsh.model.getNormal(t, uv))
                    s0 = self._air_dir(x, nn)                 # (the probe on the face's own side: before the split
                    for sgn in ((s0,) if s0 else (1, -1)):    # both sides of a thin cone are one air volume)
                        q = x + sgn * probe * nn
                        if self.region_at(q) == v:
                            probes.append(q)
                            break
            tags.append(t)
            vols.append(v)
            A += f.area
            C += f.area * f.centre
            N += f.area * n
        return dict(tags=tags, volumes=vols, probes=probes, area=A, centre=C / A if A else C,
                    normal=N / np.linalg.norm(N) if np.linalg.norm(N) else N)

    def cap_sides(self, cap: Cap, offset: float = 0.001) -> tuple[int | None, int | None]:
        """Air volumes on the +normal and -normal side of a cap (None = outside the envelope or solid)."""
        return (self.region_at(cap.centre + cap.normal * offset), self.region_at(cap.centre - cap.normal * offset))

    def surface_mesh(self, surfaces: dict[str, list[int]], h: float | None = None) -> dict[str, dict]:
        """Triangulations (m) of selected surfaces, e.g. caps for display. Clears the mesh afterwards."""
        b = self.bbox_mm
        h_mm = (h / MM) if h else float(np.linalg.norm(b[3:] - b[:3]) / 40)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h_mm)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h_mm / 10)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 24)
        want = {abs(int(s)) for ss in surfaces.values() for s in ss}
        hide = [(2, t) for _, t in gmsh.model.getEntities(2) if t not in want]
        if hide:                                         # only the faces asked for (B-278): the solid's outer faces
            gmsh.model.setVisibility(hide, 0)            # and the box round the air are not meshed. Their curves
            gmsh.option.setNumber("Mesh.MeshOnlyVisible", 1)   # still are, so each face meshes as before
        try:
            gmsh.model.mesh.generate(2)
        finally:
            if hide:
                gmsh.option.setNumber("Mesh.MeshOnlyVisible", 0)
                gmsh.model.setVisibility(hide, 1)
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        xyz = xyz.reshape(-1, 3)
        idx = np.zeros(int(tags.max()) + 1, int)
        idx[tags.astype(int)] = np.arange(len(tags))
        out = {}
        for name, ss in surfaces.items():
            tri = []
            for s in ss:
                _, _, en = gmsh.model.mesh.getElements(2, s)
                if len(en):
                    tri.append(idx[en[0].astype(int)].reshape(-1, 3))
            if tri:
                T = np.vstack(tri)
                used = np.unique(T)
                rm = -np.ones(len(xyz), int)
                rm[used] = np.arange(len(used))
                out[name] = dict(points=xyz[used] * MM, triangles=rm[T])
        gmsh.model.mesh.clear()
        return out

    def _plane_point_on_model(self, p_mm, n):
        """A plane's point moved onto the model when it lies outside the model's box (an axis plane comes with the
        other two coordinates 0: 2.5 m off for COMPOUND5, beyond the disk that stands for the plane); inside the box it
        stays as it is."""
        lo, hi = self.bbox_mm[:3], self.bbox_mm[3:]
        if np.all(p_mm >= lo - 1.0) and np.all(p_mm <= hi + 1.0):
            return p_mm
        c = (lo + hi) / 2
        return c + float((p_mm - c) @ n) * n

    # ---- section pieces stop at the openings (B-134) -------------------------------------------
    def outer_openings(self) -> list[Opening]:
        """The openings the model check finds (find_openings): where the inner air meets the outside air. Kept for
        this model; make_air clears them."""
        if getattr(self, "_outer_openings", None) is None:
            self._outer_openings = self.find_openings()
        return self._outer_openings

    def _beyond_box(self, tag: int, tol: float = 1.0) -> bool:
        """True when a surface (tag) reaches more than `tol` mm beyond the model's box: a piece of a plane that runs
        into the outside air (the inside air never leaves the box)."""
        b = np.array(self.occ.getBoundingBox(2, tag))
        return bool(np.any(b[:3] < self.bbox_mm[:3] - tol) or np.any(b[3:] > self.bbox_mm[3:] + tol))

    def _rim_loop(self, rim) -> list[int] | None:
        """The curves of the hole whose rim passes through `rim` (m, an Opening's rim point): the inner loop of a flat
        face that holds the curve nearest to it. Found by geometry, so it survives renumbering after a boolean."""
        if rim is None:
            return None
        for c, d in self.nearest_curves(rim):
            if d > 1e-4:
                break
            for f in gmsh.model.getAdjacencies(1, c)[0]:
                if gmsh.model.getType(2, f) != "Plane":
                    continue
                _, loops = self.occ.getCurveLoops(f)
                loops = [[abs(int(x)) for x in lp] for lp in loops]
                if len(loops) < 2:
                    continue
                ext = [np.ptp(np.vstack([self._curve_points(x, 8) for x in lp]), axis=0).max() for lp in loops]
                outer = int(np.argmax(ext))
                for i, lp in enumerate(loops):
                    if i != outer and c in lp:
                        return lp
        return None

    def _clip_at_openings(self, tag: int, p_mm, n, openings) -> list[int]:
        """B-134: a piece of a plane in the air (surface tag) cut at the openings it crosses (an open mouth, a driver
        cut-out): the hole's own flat surface is the cut, so no piece holds inside and outside air. Returns the
        pieces it falls into, or [tag] when it crosses no opening."""
        lo, hi = np.split(np.array(self.occ.getBoundingBox(2, tag)), 2)
        o = self.occ
        cutters = []
        for op in openings:
            if op.outline is None or len(op.outline) < 3:
                continue
            Q = np.asarray(op.outline, float) / MM
            s = (Q - p_mm) @ n
            if s.max() < 1e-3 or s.min() > -1e-3:        # the plane does not run through the hole
                continue
            if np.any(Q.min(0) - 1.0 > hi) or np.any(Q.max(0) + 1.0 < lo):
                continue
            lp = self._rim_loop(op.rim)
            if lp is None:
                continue
            try:
                cutters.append(o.addPlaneSurface([o.addCurveLoop(lp)]))
            except Exception:                            # noqa: BLE001 - a loop gmsh cannot rebuild: not cut there
                continue
        if not cutters:
            return [tag]
        o.synchronize()
        _, omap = o.fragment([(2, tag)], [(2, t) for t in cutters], removeObject=True, removeTool=True)
        o.synchronize()
        mine = [t for d, t in omap[0] if d == 2]
        rest = sorted({t for m_ in omap[1:] for d, t in m_ if d == 2} - set(mine))
        if rest:
            o.remove([(2, t) for t in rest], recursive=True)
            o.synchronize()
        return mine

    def _clip_to_box(self, tag: int, e: float = 0.3) -> list[int]:
        """A piece that still runs out of the model where no opening was found (a slanted mouth): clipped to the
        model's box, `e` mm inside it. Returns the parts inside the box."""
        o = self.occ
        bb = self.bbox_mm
        box = o.addBox(bb[0] + e, bb[1] + e, bb[2] + e, bb[3] - bb[0] - 2 * e, bb[4] - bb[1] - 2 * e, bb[5] - bb[2] - 2 * e)
        cl, _ = o.intersect([(2, tag)], [(3, box)], removeObject=True, removeTool=True)
        o.synchronize()
        return [t for d, t in cl if d == 2]

    def _inside_parts(self, tag: int, p_mm, n, openings=None) -> list[int]:
        """A piece of a plane in the air without the outside air (B-134): cut at the openings it crosses, and a part
        that still runs out of the model clipped to the model's box. `openings` default: the model check's, found
        here only for a piece that runs out of the model."""
        leaky = self._beyond_box(tag)
        if openings is None:
            openings = self.outer_openings() if leaky or getattr(self, "_outer_openings", None) is not None else []
        parts = self._clip_at_openings(tag, p_mm, n, openings) if openings else [tag]
        out = []
        for t in parts:
            out += self._clip_to_box(t) if self._beyond_box(t) else [t]
        return out

    def section_cap(self, name: str, point, normal, click, clip=None) -> Cap:
        """Section plane through `point` with `normal`, clipped to the air piece containing the click. `click` may
        hold several points (k x 3): the surface is then made of each piece clicked, e.g. a passage that braces
        cross is cut into pieces by them and is closed only by all of them together. `clip` (m, [x0, y0, z0, x1,
        y1, z1]) limits the plane to a box first (a cut Check paths offers: its own space's cross-section).
        A clicked piece that crosses an opening of the model is cut there, and the clicked part is kept: the
        surface never holds outside air (B-134). Before, it ran on into the outside and cut the Exterior in two."""
        o = self.occ
        p = np.asarray(point, float) / MM
        n = np.asarray(normal, float)
        n /= np.linalg.norm(n)
        clicks = np.atleast_2d(np.asarray(click, float)) / MM
        R = np.linalg.norm(self.bbox_mm[3:] - self.bbox_mm[:3]) * 2
        p = self._plane_point_on_model(p, n)
        disk = o.addDisk(*p, R, R, zAxis=list(n), xAxis=list(_perp(n)))
        if clip is not None:
            lo, hi = np.asarray(clip[:3], float) / MM, np.asarray(clip[3:], float) / MM
            box = o.addBox(*lo, *(hi - lo))
            cl, _ = o.intersect([(2, disk)], [(3, box)], removeObject=True, removeTool=True)
            disk = next(t for d_, t in cl if d_ == 2)
        pieces, _ = o.intersect([(2, disk)], [(3, v) for v in self.air], removeObject=True, removeTool=False)
        o.synchronize()
        pieces = [t for d, t in pieces if d == 2]
        areas = [o.getMass(2, t) * MM ** 2 for t in pieces]
        keep, parts = [], {}                             # parts: a clicked piece without its outside air (B-134)
        for c in clicks:
            hit = [t for t in pieces if point_on_face(t, c, tol=1e-3)]
            if len(hit) != 1:
                if len(clicks) > 1:                          # several points: those inside a piece choose it
                    continue
                raise ValueError(f"the click lies in {len(hit)} of the {len(pieces)} section pieces. Click inside one "
                                 "piece")
            if hit[0] not in parts:
                parts[hit[0]] = self._inside_parts(hit[0], p, n)
            hit = [t for t in parts[hit[0]] if point_on_face(t, c, tol=1e-3)]
            if not hit:
                if len(clicks) > 1:
                    continue
                raise ValueError("the click lies in the outside air. Click a piece inside the model")
            if hit[0] not in keep:
                keep.append(hit[0])
        if not keep:
            raise ValueError(f"none of the {len(clicks)} points lies in one of the {len(pieces)} section pieces")
        now = [t for t in pieces if t not in parts] + [t for ts in parts.values() for t in ts]
        o.remove([(2, t) for t in now if t not in keep], recursive=True)
        o.synchronize()
        A = [o.getMass(2, t) for t in keep]
        ctr = sum(np.array(o.getCenterOfMass(2, t)) * a for t, a in zip(keep, A)) / sum(A)
        cap = Cap(name, keep[0], ctr * MM, n, sum(A) * MM ** 2, dict(method="section", piece_areas=areas, pieces=keep))
        self.caps[name] = cap
        return cap

    def section_pieces(self, point, normal, wall_offset: float = 0.0005, openings=None) -> list[dict]:
        """The pieces of inside air a plane cuts (m): the candidates for a section surface.

        A piece that crosses an opening of the model (an open mouth, a driver cut-out) is cut there, as the build
        cuts it (section_cap, B-134): its inside part is listed up to the opening. A part that still runs out of the
        model, where no opening was found, is clipped to the model's box. Pieces of the outside air (most of their
        outline on the model's box) and pieces lying flat on a wall (air on one side only, when the plane is that of
        a face) are left out. Each piece has its area, a point that lies on it (to choose it later) and a
        triangulation for display. `openings`: the model check's (outer_openings), found here when not given.
        """
        o = self.occ
        p = np.asarray(point, float) / MM
        n = np.asarray(normal, float)
        n /= np.linalg.norm(n)
        bb = self.bbox_mm
        R = np.linalg.norm(bb[3:] - bb[:3]) * 2
        p = self._plane_point_on_model(p, n)
        disk = o.addDisk(*p, R, R, zAxis=list(n), xAxis=list(_perp(n)))
        e = 0.3                                          # mm inside the box: not on the outer faces themselves
        cut, _ = o.intersect([(2, disk)], [(3, v) for v in self.air], removeObject=True, removeTool=False)
        o.synchronize()
        raw = [t for d, t in cut if d == 2]
        if openings is None and any(self._beyond_box(t) for t in raw):
            openings = self.outer_openings()
        inside = [q for t in raw for q in self._inside_parts(t, p, n, openings or [])]
        meshes = self.surface_mesh({t: [t] for t in inside}) if inside else {}
        out = []
        for t in inside:
            msh = meshes.get(t)
            if msh is None:
                continue
            P, T = msh["points"], msh["triangles"]
            if _outline_on_box(P, T, bb * MM, (e + 0.7) * MM) > 0.4:
                continue                                      # outside air around the cabinet, inside its box
            areas = 0.5 * np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1)
            on = P[T[int(np.argmax(areas))]].mean(0)          # centroid of the largest triangle: on the piece
            if self.region_at(on + n * wall_offset) is None or self.region_at(on - n * wall_offset) is None:
                continue                                      # flat on a wall: solid on one side
            area = o.getMass(2, t) * MM ** 2
            if area < 1e-5:                                   # under 0.1 cm2: a sliver between touching faces
                continue
            out.append(dict(area=area, centre=np.array(o.getCenterOfMass(2, t)) * MM, point=on, mesh=msh))
        out.sort(key=lambda d: -d["area"])
        return out

    def cap_from_face(self, name: str, tag: int, normal=None) -> Cap:
        """An existing air face (e.g. an opening found on the envelope) used as a cap."""
        f = self.face(tag)
        cap = Cap(name, tag, f.centre, f.normal if normal is None else np.asarray(normal, float), f.area,
                  dict(method="face"))
        self.caps[name] = cap
        return cap

    # ---- regions --------------------------------------------------------------------------
    def split(self, sub_roles=SUB_ROLES) -> list[Region]:
        """Fragment the air with every free (not yet embedded) cap; return the resulting air regions.

        B-119: a cap whose role (info["role"]) is in `sub_roles` and whose pieces lie between different pairs of air
        volumes (two crossing interfaces; one interface clicked over pieces in several spaces) becomes one surface per
        pair: the group holding its first separating piece keeps the cap, every other group is a sub-surface
        "<name>b", "<name>c", ... (sub_surface_name) with the same role and normal, its own pieces, area and centre,
        and info["parent"] = the cap's name. Before, a space listed the cap by its first piece only, so a piece
        between two other spaces joined nothing and acted as a wall."""
        o = self.occ
        free = [c for c in self.caps.values() if c.info.get("method") in ("rim", "section", "edge")]
        if free:                                         # (fragmenting with no tools would drop the air)
            tools = [(c, t) for c in free for t in c.info.get("pieces", [c.tag])]
            out, omap = o.fragment([(3, v) for v in self.air], [(2, t) for _, t in tools])
            o.synchronize()
            frags = {}
            for (c, _), m in zip(tools, omap[len(self.air):]):
                frags.setdefault(c.name, []).extend(t for d, t in m if d == 2)
            self.air = [t for d, t in out if d == 3]
            for c in free:
                c.tag = frags[c.name][0]
                c.info["fragments"] = frags[c.name]
                c.info.pop("pieces", None)
                if c.info.get("role") in sub_roles and len(frags[c.name]) > 1:
                    self._sub_surfaces(c)
        # caps that were existing faces may have been renumbered: re-find them by centre and area
        for c in self.caps.values():
            if c.info.get("method") == "face":
                c.tag = self.find_face(c.centre, c.area)
        regions = []
        for v in self.air:
            b = set(self.boundary_faces(v))
            regions.append(Region(f"air{v}", v, self.volume(v), [c.name for c in self.caps.values() if c.tag in b]))
        return regions

    def _sub_surfaces(self, c: Cap) -> None:
        """Split cap c (fragmented, info["fragments"]) into one surface per pair of air volumes its pieces lie between
        (split, B-119). A piece with air of one volume on both sides, or next to a sliver, joins nothing new: it
        stays with the first group. Changes c in place and adds the sub-surfaces to self.caps."""
        keys, groups, loose = [], [], []
        for t in c.info["fragments"]:
            try:
                vols = frozenset(int(v) for v in gmsh.model.getAdjacencies(2, abs(t))[0])
            except Exception:                            # noqa: BLE001 - a piece gone: kept with the first group
                vols = frozenset()
            if len(vols) != 2 or any(self.volume(v) < SLIVER_M3 for v in vols):
                loose.append(t)
            elif vols in keys:
                groups[keys.index(vols)].append(t)
            else:
                keys.append(vols)
                groups.append([t])
        if len(groups) < 2:
            return
        groups[0] += loose
        taken = set(self.caps)
        for i, g in enumerate(groups):
            A = [self.occ.getMass(2, abs(t)) for t in g]
            ctr = sum(np.array(self.occ.getCenterOfMass(2, abs(t))) * a for t, a in zip(g, A)) / max(sum(A), 1e-30)
            if i == 0:                                   # the cap keeps its first group: its own area and centre
                c.tag, c.area, c.centre = g[0], sum(A) * MM ** 2, ctr * MM
                c.info["fragments"] = g
                continue
            k = 1
            while (name := sub_surface_name(c.name, k)) in taken:
                k += 1
            taken.add(name)
            self.caps[name] = Cap(name, g[0], ctr * MM, np.asarray(c.normal, float).copy(), sum(A) * MM ** 2,
                                  dict(c.info, fragments=list(g), parent=c.name))

    def find_face(self, centre, area: float, tol: float = 1e-6) -> int:
        """Face of the current air whose centre and area match (tolerances in m and relative)."""
        best = None
        for v in self.air:
            for t in self.boundary_faces(v):
                f = self.face(t)
                d = np.linalg.norm(f.centre - np.asarray(centre))
                if abs(f.area - area) <= 1e-6 * max(area, 1e-12) + 1e-12 and (best is None or d < best[0]):
                    best = (d, t)
        if best is None or best[0] > 1e-3 + tol:
            raise LookupError("face not found")
        return best[1]

    def name_regions(self, regions: list[Region], names: dict[str, str]) -> dict[str, Region]:
        """Assign names by a rule {name: rule}; rules: 'largest', 'smallest', 'caps:a,b' (touches exactly these)."""
        left = list(regions)
        out = {}
        for nm, rule in names.items():
            if rule.startswith("caps:"):
                want = set(rule[5:].split(","))
                r = next(r for r in left if set(r.caps) == want)
            elif rule == "largest":
                r = max(left, key=lambda r: r.volume)
            elif rule == "smallest":
                r = min(left, key=lambda r: r.volume)
            else:
                raise ValueError(rule)
            left.remove(r)
            r.name = nm
            out[nm] = r
        self.regions = out
        return out


def point_on_face(tag: int, x_mm, tol: float = 1e-6) -> bool:
    """True if the point (model units) lies on the trimmed face, not just on its underlying surface."""
    cp = np.array(gmsh.model.getClosestPoint(2, tag, list(x_mm))[0])
    return bool(np.linalg.norm(cp - np.asarray(x_mm)) < tol and gmsh.model.isInside(2, tag, list(x_mm)) > 0)


def _fit_circle(P):
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c)
    nrm = vt[2]
    e1, e2 = vt[0], vt[1]
    X = np.c_[(P - c) @ e1, (P - c) @ e2]
    A = np.c_[2 * X, np.ones(len(X))]
    s = np.linalg.lstsq(A, (X ** 2).sum(1), rcond=None)[0]
    ctr = c + s[0] * e1 + s[1] * e2
    return ctr, nrm, float(np.sqrt(s[2] + s[0] ** 2 + s[1] ** 2))


def _outline_on_box(P, T, box_m, tol) -> float:
    """Share of a triangulated piece's outline (by length) that lies on the faces of a box (m)."""
    E = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    u, c = np.unique(E, axis=0, return_counts=True)
    b = u[c == 1]                                      # boundary edges: in one triangle only
    if not len(b):
        return 0.0
    A, B = P[b[:, 0]], P[b[:, 1]]
    L = np.linalg.norm(B - A, axis=1)
    M = (A + B) / 2
    d = np.minimum(np.abs(M - box_m[:3]), np.abs(M - box_m[3:])).min(axis=1)
    return float(L[d < tol].sum() / max(L.sum(), 1e-12))


def _slab(k: int, f, pl: dict, other_box) -> tuple:
    """The slab a plate fills along axis k: (k, lo, hi, box of its two faces) in metres."""
    a = float(f.centre[k])
    z = a - float(pl["normal"][k]) * pl["thickness"]
    fb, ob = np.asarray(f.bbox, float), np.asarray(other_box, float)
    return k, min(a, z), max(a, z), np.r_[np.minimum(fb[:3], ob[:3]), np.maximum(fb[3:], ob[3:])]


def _in_slab(slabs, k: int, f, tol: float = 2e-4):
    """The slab of a plate found already that a planar face lies in: the same axis, its plane within the plate's
    thickness, its extent overlapping the plate's face; else None."""
    c = float(f.centre[k])
    fb = np.asarray(f.bbox, float)
    for sl in slabs:
        kk, lo, hi, bb = sl[0], sl[1], sl[2], sl[3]
        if kk != k or not (lo - tol <= c <= hi + tol):
            continue
        if all(fb[j + 3] > bb[j] + tol and fb[j] < bb[j + 3] - tol for j in range(3) if j != k):
            return sl
    return None


def _same_slab(slabs, slab, tol: float = 2e-4) -> bool:
    """A plate found already fills most of this slab: the same axis, more than half the thinner one's thickness in
    common and their boxes overlapping in the plate's plane."""
    k, lo, hi, bb = slab
    for sl in slabs:
        if sl[0] != k:
            continue
        common = min(hi, sl[2]) - max(lo, sl[1])
        if common <= 0.5 * min(hi - lo, sl[2] - sl[1]):
            continue
        if all(bb[j + 3] > sl[3][j] + tol and bb[j] < sl[3][j + 3] - tol for j in range(3) if j != k):
            return True
    return False


def _perp(n):
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    v = np.cross(n, a)
    return v / np.linalg.norm(v)
