"""Meshing of air regions with Gmsh and conversion to scikit-fem meshes (SI units).

Boundary facets are grouped by the cap or face they lie on, so solvers address terminals by name
("throat", "mouth", "driver") rather than by coordinates.  Meshing removes the volumes that are not
meshed from the Gmsh model, so it is the last step of a geometry session, unless keep is given: the model is then
put back afterwards (`kept`), for the next mesh on the same build (the jobs of a Tier 1 run).
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import gmsh
import numpy as np
from skfem import MeshTet, MeshTri
from skfem.mapping import MappingIsoparametric

from .geometry import MM, StepModel, point_on_face


@dataclass
class MeshData:
    mesh: object                                   # skfem MeshTri (2D section) or MeshTet (3D)
    elements: dict[str, np.ndarray] = field(default_factory=dict)   # region name -> element indices
    facets: dict[str, np.ndarray] = field(default_factory=dict)     # cap name -> facet indices
    stats: dict = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return self.mesh.dim()


def _set_sizes(h: float, hmin: float | None, curvature: int):
    gmsh.option.setNumber("Mesh.MeshSizeMax", h / MM)
    gmsh.option.setNumber("Mesh.MeshSizeMin", (hmin if hmin is not None else h / 2) / MM)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curvature)


def _node_index():
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    xyz = xyz.reshape(-1, 3)
    idx = np.zeros(int(tags.max()) + 1, int)
    idx[tags.astype(int)] = np.arange(len(tags))
    return idx, xyz


def _quality(vols, name: str = "minSICN") -> np.ndarray:
    """gmsh's element quality `name` of the tetrahedra of volumes vols."""
    etags = [gmsh.model.mesh.getElements(3, v)[1][0] for v in vols]
    return gmsh.model.mesh.getElementQualities(np.concatenate(etags), name)


def _compact(xyz, T):
    used = np.unique(T)
    rm = -np.ones(len(xyz), int)
    rm[used] = np.arange(len(used))
    return xyz[used], rm


WELD_MM = 1e-3                 # mm: mesh nodes closer than this are one node (B-234)


def _weld(xyz, T, tol: float = WELD_MM):
    """Mesh nodes closer than tol (mm) made one, and the tetrahedra that collapse dropped: (T, kept rows, node map).
    A CAD edge of a few nanometres (FLH1: 4e-6 mm where two plan outlines meet) gives tetrahedra of quality
    1e-7, and the potential solve's multigrid stalls on them (309,367 mesh points, 400 cycles, residual 2e-3).
    Welded: 243 tetrahedra dropped, 173 cycles to 1e-10. Not welded when it would turn a tetrahedron inside out."""
    from scipy.spatial import cKDTree
    used = np.unique(T)
    pairs = cKDTree(xyz[used]).query_pairs(tol, output_type="ndarray")
    rep = np.arange(len(xyz))
    if not len(pairs):
        return T, np.ones(len(T), bool), rep
    pairs = used[pairs]

    def find(x):
        while rep[x] != x:
            rep[x] = rep[rep[x]]
            x = rep[x]
        return x
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            rep[max(ra, rb)] = min(ra, rb)
    rep = np.array([find(i) for i in range(len(rep))])
    W = rep[T]
    S = np.sort(W, axis=1)
    keep = np.all(S[:, 1:] != S[:, :-1], axis=1)
    P = xyz[W[keep]]
    v0 = xyz[T[keep]]
    det = lambda Q: np.einsum("ij,ij->i", Q[:, 1] - Q[:, 0], np.cross(Q[:, 2] - Q[:, 0], Q[:, 3] - Q[:, 0]))
    if np.any(np.sign(det(P)) != np.sign(det(v0))):
        return T, np.ones(len(T), bool), np.arange(len(xyz))
    return W[keep], keep, rep


def _facet_lookup(mesh_facets):
    return {tuple(c): i for i, c in enumerate(np.sort(mesh_facets, axis=0).T)}


def cap_faces(cap) -> list[int]:
    """The cap's faces that still exist in the gmsh model. A cap crossed by another one is fragmented into pieces
    (cap.info["fragments"]); meshing a region alone removes the other air volumes and, with them, a piece that bounds
    only removed air (B-119, FINAL: Interface 1's 103 cm² piece between Air 3 and Air 5, gone when Air 1 is meshed).
    The pieces bounding the meshed air are kept."""
    alive = {t for _, t in gmsh.model.getEntities(2)}
    return [s for s in cap.info.get("fragments", [cap.tag]) if abs(s) in alive]


# ---- curved (second-order, isoparametric) tetrahedra -----------------------------------------------------------
# A curved mesh is a skfem MeshTet2: doflocs = the vertices (first nvertices columns) and then one mid-edge node per
# edge (column nvertices + edge index, the ElementTetP2 DOF order), t = the four vertices per tetrahedron. Gmsh puts
# the mid-edge nodes of boundary and interface edges on the CAD (setOrder(2)), so a round bore meshed with a few cells
# per circle keeps its area (a quadratic arc; the inscribed polygon of the straight mesh is 4.5 % low at 12 per circle)
# and the cost of the fine bore cells is not needed. Everything that splits, drops or renumbers the mesh works on the
# vertices (topology) and carries the mid-edge nodes per (tetrahedron, local edge): curve_like.
GMSH_TET10_EDGES = [4, 5, 6, 7, 9, 8]    # gmsh tet10 node of each skfem local edge (0,1) (1,2) (0,2) (0,3) (1,3) (2,3)


def is_curved(mesh) -> bool:
    """A second-order (curved) tetrahedral mesh: mid-edge nodes beyond the vertices."""
    return mesh.dim() == 3 and mesh.doflocs.shape[1] > mesh.nvertices


def vertices(mesh) -> np.ndarray:
    """(3, nvertices) vertex coordinates (a curved mesh's doflocs also hold its mid-edge nodes)."""
    return mesh.doflocs[:, :mesh.nvertices]


def edge_midnodes(mesh) -> np.ndarray:
    """(3, 6, nelements) position of the mid-edge node of each local edge of each tetrahedron (skfem's local edge
    order); the straight midpoints for a straight mesh."""
    if is_curved(mesh):
        return mesh.doflocs[:, mesh.nvertices + mesh.t2e]
    P, T = mesh.p, mesh.t
    E = np.array([[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]])
    return 0.5 * (P[:, T[E[:, 0]]] + P[:, T[E[:, 1]]])


def curved_mesh(p, t, mids):
    """A MeshTet2 of vertices p (3, n), tetrahedra t (4, ne) and mid-edge nodes mids (3, 6, ne) per local edge."""
    from skfem import MeshTet2
    lin = MeshTet(np.asarray(p, float), np.asarray(t))
    nv, t2e = lin.nvertices, lin.t2e
    doflocs = np.zeros((3, nv + lin.nedges))
    doflocs[:, :nv] = lin.p[:, :nv]
    doflocs[:, nv + t2e] = mids
    return MeshTet2(doflocs, lin.t)


def curve_like(lin, src, tets) -> object:
    """The straight mesh `lin` (a split or compacted copy of `src`, whose tetrahedron i is src's tetrahedron tets[i]
    with its vertices in the same local order) curved as src is: each local edge takes src's mid-edge node. lin
    itself when src is straight."""
    if not is_curved(src):
        return lin
    return curved_mesh(vertices(lin), lin.t, edge_midnodes(src)[:, :, np.asarray(tets, int)])


def facet_mapping(mesh):
    """The mapping to give skfem's FacetBasis on a curved mesh (None: the mesh's own, for a straight mesh). skfem
    finds the facet quadrature points in their tetrahedron by Newton's method from the reference point (0.5, 0.5,
    0.5), clipped to the unit cube: on curved cells of a real model it does not converge (a design's port ends). This
    one starts from the straight tetrahedron's coordinates (exact on a straight cell) and does not clip."""
    return CurvedMapping(mesh, mesh.elem(), mesh.bndelem) if is_curved(mesh) else None


class CurvedMapError(ArithmeticError):
    """A point of a curved mesh not found in its tetrahedron (an inverted or nearly inverted element): the whole rule
    meshes the group again straight (tier2._mesh_group)."""


class CurvedMapping(MappingIsoparametric):
    """skfem's isoparametric mapping with a robust inverse (facet_mapping). A FacetBasis maps its reference facet
    points out (G) and straight back into their tetrahedron (invF): those points lie on a face of the reference
    tetrahedron, at the facet coordinates G was given, so invF takes them from there (2c, 19.11: no Newton steps, the
    FINAL assembly 2.3 s less). Any other point goes through Newton's method."""

    def G(self, X, find=None):
        x = super().G(X, find=find)
        self._facet_pts = (x, np.asarray(X), None if find is None else np.asarray(find))
        return x

    def _facet_ref(self, x, tind):
        """The reference coordinates of points G just made on facets find in tetrahedra tind, or None."""
        c = getattr(self, "_facet_pts", None)
        if c is None or c[0] is not x or c[2] is None or tind is None:
            return None
        _x, X, find = c
        m = self.mesh
        tind = np.asarray(tind)
        fv = m.facets[:, find]                                        # (3, n) the facet's vertices, G's order
        tv = m.t[:, tind]                                             # (4, n) the tetrahedron's vertices
        loc = np.argmax(tv[None, :, :] == fv[:, None, :], axis=1)     # (3, n) their local indices
        if not np.all(np.take_along_axis(tv, loc, axis=0) == fv):
            return None
        V = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)   # reference vertices (3, 4)
        lam = np.stack([1 - X[0] - X[1], X[0], X[1]])                 # (3, nq) barycentric on the facet
        P = V[:, loc]                                                 # (3 dims, 3 facet vertices, n)
        Y = np.einsum("dvn,vq->dnq", P, lam)
        if float(self.detDF(Y, tind).min()) <= 0:
            raise CurvedMapError("Curved mesh with an inverted element")
        return Y

    def detDF(self, X, tind=None, J=None):
        try:
            return super().detDF(X, tind, J=J)
        except Exception as ex:                                       # skfem raises a plain Exception on det J = 0: the
            if "Zero Jacobian" in str(ex):                            # whole rule then meshes straight (VM 21.11)
                raise CurvedMapError("Curved mesh with a flat element") from ex
            raise

    def invF(self, x, tind=None, newton_max_iters=30, newton_tol=1e-12):
        Y = self._facet_ref(x, tind)
        if Y is not None:
            return Y
        m = self.mesh
        T = m.t if tind is None else m.t[:, tind]
        P = m.doflocs[:, :m.nvertices]
        x0 = P[:, T[0]]                                               # (3, n)
        J = np.stack([P[:, T[k]] - x0 for k in (1, 2, 3)], axis=-1)   # (3, n, 3): columns x1 - x0, ...
        J = np.transpose(J, (1, 0, 2))                                # (n, 3, 3)
        X = np.linalg.solve(J, np.transpose(x - x0[:, :, None], (1, 0, 2)))   # (n, 3, nq)
        X = np.ascontiguousarray(np.transpose(X, (1, 0, 2)))
        for _ in range(newton_max_iters):
            dX = np.einsum("ijkl,jkl->ikl", self.invDF(X, tind), x - self.F(X, tind))
            X = X + dX
            if float(np.abs(dX).max()) < newton_tol:
                return X
        scale = np.abs(J).max(axis=(1, 2))[None, :, None]             # (the cells' size, m)
        if float((np.abs(x - self.F(X, tind)) / scale).max()) < 1e-9:  # converged to round-off of the map
            return X
        raise CurvedMapError("Curved mesh with an inverted element")


REF_NODES = np.array([[0, 1, 0, 0, .5, .5, 0, .5, 0, 0],      # the P2 tetrahedron's vertices and mid-edge points
                      [0, 0, 1, 0, 0, .5, .5, 0, .5, 0],
                      [0, 0, 0, 1, 0, 0, 0, .5, .5, .5]], float)


def detj_ratios(mesh, intorder: int = 4) -> np.ndarray:
    """(nelements,) each tetrahedron's smallest Jacobian determinant, relative to its straight tetrahedron's, over the
    quadrature points of the assembly (fem.Interior: intorder 4) and its ten nodes: <= 0 is an inverted (invalid)
    curved element; 1 for a straight mesh."""
    if not is_curved(mesh):
        return np.ones(mesh.nelements)
    from skfem.quadrature import get_quadrature
    X = np.hstack([get_quadrature(mesh.refdom, intorder)[0], REF_NODES])
    mp = mesh._mapping()                                  # (not a Basis, nor detDF: they raise on det J = 0, and a
    J = [[mp._J(i, j, X) for j in range(3)] for i in range(3)]   # flat tetrahedron stopped this check, VM 21.11)
    d = (J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0])
         + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]))        # (ne, nq + 10)
    d0 = _straight_dets(mesh)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (d / d0[:, None]).min(axis=1)
    r[flat_mask(mesh, d0)] = 0.0                          # a flat tetrahedron (det J = 0, VM 21.11): 0 / 0 was NaN, which
    return np.nan_to_num(r, nan=0.0)                      # no check caught, and skfem stopped on it


def _straight_dets(mesh) -> np.ndarray:
    """(nelements,) each straight tetrahedron's Jacobian determinant, six times its signed volume."""
    P, T = vertices(mesh), mesh.t
    a, b_, c = (P[:, T[k]] - P[:, T[0]] for k in (1, 2, 3))
    return np.einsum("in,in->n", a, np.cross(b_.T, c.T).T)


FLAT_REL = 1e-9       # a tetrahedron whose volume is below this share of its own longest edge cubed is flat: four
                      # points in one plane, det J = 0 at every point (skfem: "Zero Jacobian determinant")


def flat_mask(mesh, d0=None) -> np.ndarray:
    """(nelements,) True for a flat tetrahedron (FLAT_REL), of the straight or the curved mesh's vertices."""
    if not mesh.nelements:
        return np.zeros(0, bool)
    d0 = _straight_dets(mesh) if d0 is None else d0
    P, T = vertices(mesh), mesh.t
    e = np.max([np.linalg.norm(P[:, T[i]] - P[:, T[j]], axis=0) for i in range(4) for j in range(i + 1, 4)], axis=0)
    return np.abs(d0) <= FLAT_REL * 6.0 * e ** 3


# B-384: a narrow face meshed with no inner node keeps the triangles gmsh made in its parameter space. Portable 1's
# healing joints leave 0.25 mm strips, surfaces of extrusion whose u runs along a SolidWorks B-spline in metres and
# whose v across the strip in mm: 37 mm long is 0.037 in u, 0.25 mm wide is 0.25 in v. There all 35 triangles of the
# strip met the middle node of its short end, up to 37 mm long and 0.25 mm wide. The air's tetrahedra meet the strip
# with other diagonals, and the volume mesher filled the difference with 20-23 flat tetrahedra at every size, curved
# and straight. Those flat tetrahedra form a layer of no volume between two triangulations of the same plane: with
# the layer dropped, the air's own faces are the wall there (flat_layers). Flipping the strip's triangles before the
# volume mesh instead made gmsh fail to recover the surface at 15 mm, next to the 15 mm blend that meets it tangent.
LAYER_AREA = 1e-6     # a flat layer: the area of its wall faces and of its faces on the air agree to this share
LAYER_REL = 1e-7      # the layer's tetrahedra: volume below this share of the longest edge cubed, as FLAT_REL.
                      # Portable 1 at 41 mm: 20 flat ones below 1e-9 and 8 more up to 2.1e-9 make the layer, all within
                      # 0.74 um of the strip's plane. The next tetrahedra, 1e-6 and up, lie elsewhere


def _tri_area(P, F) -> np.ndarray:
    """(n,) the areas of the triangles F (n, 3) of the points P (m, 3)."""
    return 0.5 * np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1)


def flat_layers(P, T, held=()) -> np.ndarray:
    """(n,) True for the tetrahedra of T (n, 4) that make a layer of no volume on a wall (B-384): each set of
    tetrahedra below LAYER_REL, joined by their faces, with a flat one (FLAT_REL) among them, whose faces on the wall
    (the mesh's boundary) cover the same area as its faces on the air (the other tetrahedra). Dropped, the air's faces
    are the wall there and nothing else changes. A set with no face on the wall lies inside the air, and one with a face
    among held (sorted node triples of the caps and face groups, or a function that gives them, called only when there
    is a flat tetrahedron) lies on an opening. Both are kept, so the mesh check still finds them. P (m, 3)."""
    T = np.asarray(T)
    out = np.zeros(len(T), bool)
    if not len(T):
        return out
    Q = P[T]
    d0 = np.abs(np.einsum("ij,ij->i", Q[:, 1] - Q[:, 0], np.cross(Q[:, 2] - Q[:, 0], Q[:, 3] - Q[:, 0])))
    e3 = 6.0 * np.max([np.linalg.norm(Q[:, i] - Q[:, j], axis=1) for i in range(4) for j in range(i + 1, 4)],
                      axis=0) ** 3
    flat = d0 <= FLAT_REL * e3
    if not flat.any():
        return out
    inlayer = d0 <= LAYER_REL * e3
    cand = np.flatnonzero(inlayer)
    F = np.sort(T[:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]], axis=2).reshape(-1, 3)
    _, inv, cnt = np.unique(F, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    owners = {}
    for k in np.flatnonzero(np.isin(inv, inv.reshape(-1, 4)[cand].ravel())):
        owners.setdefault(int(inv[k]), []).append(k // 4)
    parent = {int(t): int(t) for t in cand}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for ts in owners.values():
        if len(ts) == 2 and inlayer[ts[0]] and inlayer[ts[1]]:
            parent[find(ts[0])] = find(ts[1])
    sets = {}
    for t in cand:
        sets.setdefault(find(int(t)), []).append(int(t))
    held = set(held() if callable(held) else held)
    for ts in sets.values():
        if not flat[ts].any():
            continue
        wall, air, ok = 0.0, 0.0, True
        for t in ts:
            for f in range(4):
                u, tri = int(inv[4 * t + f]), F[4 * t + f]
                if cnt[u] == 1:
                    wall += float(_tri_area(P, tri[None])[0])
                    ok = ok and tuple(int(x) for x in tri) not in held
                elif not all(inlayer[o] for o in owners[u]):
                    air += float(_tri_area(P, tri[None])[0])
        if ok and wall > 0 and abs(wall - air) <= LAYER_AREA * max(wall, air):
            out[ts] = True
    return out


# B-185: a thin air gap (a slit between two panels that do not quite meet) meshed at the global size is spanned by
# sliver tetrahedra many times longer than the gap is wide. Their P2 field carries far more flow through the gap than
# it can: TH1's 0.8-1.6 mm slit between panel A and the stack panel, 12 mm long, short-circuited about 1 m of the
# horn at h 148 mm: P3 at 98 Hz gone, SPL 15 dB low at 120 Hz. Cells of THIN_CELLS times the gap there give the
# converged result: P3 98.8 Hz at 39k mesh points, 99.1 Hz with h 25 mm everywhere at 205k.
THIN_Q = 0.02          # straight-tetrahedron quality 6 sqrt(2) V / Lmax^3 below this ...
THIN_EDGE = 1.0 / 8.0  # ... with its shortest edge below this share of h: a thin gap
THIN_CELLS = 6.0       # cell size there: this many times the shortest edge ...
THIN_MIN = 0.0015      # m: ... at least this
THIN_SPAN = 3.0        # a sliver up to this many times its size long is resolved
THIN_REACH = 2.0       # the size holds within this many cells of the sliver's points ...
THIN_GROW = 0.5        # ... and grows to h at this slope beyond
THIN_GAP_MIN = 0.0005  # m: a sliver's shortest edge below this is a tiny CAD face or edge, no gap (B-201)
THIN_SCALE = 16.0      # the cells at a gap at least h / THIN_SCALE: the count follows the mesh size (B-201)


def thin_sized(spots: list, h: float) -> list:
    """thin_spots(raw=True) with their sizes for a mesh of size h: THIN_CELLS times the sliver's edge, within
    max(THIN_MIN, h / THIN_SCALE) and h / 2. Each size grows with h, so a larger h never meshes a spot finer (B-282)."""
    lo, hi = max(THIN_MIN, h / THIN_SCALE), h / 2
    return [(x, y, z, float(min(max(s, lo), hi))) for x, y, z, s in spots]


def thin_spots(mesh, h: float, raw: bool = False) -> list:
    """[(x, y, z, size)] in m: the slivers across thin gaps (THIN_Q, THIN_EDGE) that are longer than THIN_SPAN times
    their size, by their shortest edge: its two ends, on the gap's two walls, and its midpoint, with the size
    THIN_CELLS times that edge, THIN_MIN to h / 2. raw: the size THIN_CELLS times the edge, not clipped (thin_sized
    clips it for another mesh size). [] when the mesh has none."""
    if not mesh.nelements:
        return []
    P, T = vertices(mesh), mesh.t[:4]
    X = P[:, T]                                           # (3, 4, ne)
    pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    L = np.array([np.linalg.norm(X[:, i] - X[:, j], axis=0) for i, j in pairs])
    a, b, c = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]
    v = np.abs(np.einsum("ij,ij->j", a, np.cross(b.T, c.T).T)) / 6.0
    q = 6.0 * np.sqrt(2.0) * v / np.maximum(L.max(0), 1e-30) ** 3
    s = np.clip(THIN_CELLS * L.min(0), max(THIN_MIN, h / THIN_SCALE), h / 2)
    bad = np.where((q < THIN_Q) & (L.min(0) < THIN_EDGE * h) & (L.min(0) >= THIN_GAP_MIN)
                   & (L.max(0) > THIN_SPAN * s))[0]
    out = []
    for k in bad.tolist():
        i, j = pairs[int(np.argmin(L[:, k]))]
        sz = float(THIN_CELLS * L[:, k].min()) if raw else float(s[k])
        for x in (X[:, i, k], X[:, j, k], (X[:, i, k] + X[:, j, k]) / 2):
            out.append((float(x[0]), float(x[1]), float(x[2]), sz))
    return out


def _thin_fields(thin, h: float) -> list:
    """gmsh Ball fields for thin_spots: the spot's size within THIN_REACH of its cells, growing to h at the slope
    THIN_GROW beyond. Spots closer than half their size are merged, the smaller size kept."""
    best = {}
    for x, y, z, sz in thin:
        k = (round(x / (sz / 2)), round(y / (sz / 2)), round(z / (sz / 2)), round(sz, 6))
        best[k] = (x, y, z, sz)
    f = gmsh.model.mesh.field
    out = []
    for x, y, z, sz in best.values():
        if sz >= h:
            continue
        b = f.add("Ball")
        f.setNumber(b, "XCenter", x / MM)
        f.setNumber(b, "YCenter", y / MM)
        f.setNumber(b, "ZCenter", z / MM)
        f.setNumber(b, "Radius", THIN_REACH * sz / MM)
        f.setNumber(b, "Thickness", (h - sz) / THIN_GROW / MM)
        f.setNumber(b, "VIn", sz / MM)
        f.setNumber(b, "VOut", h / MM)
        out.append(b)
    return out


def min_detj(mesh, intorder: int = 4) -> float:
    """Smallest det J ratio of the mesh (detj_ratios): <= 0 an inverted curved element; 1 for a straight mesh."""
    return float(detj_ratios(mesh, intorder).min()) if mesh.nelements else 1.0


DETJ_FLOOR = 0.02     # a curved tetrahedron whose det J ratio is below this is made less curved (straighten_inverted;
                      # FINAL Air 1 + 4 + 5: 31 tetrahedra, port end area -0.005 %; a floor of 0.05 or 0.1 changed
                      # 276 / 283 tetrahedra and put the area at -0.09 %; straight to the midpoints at 0.1: -0.37 %)


def straighten_inverted(mesh, floor: float = DETJ_FLOOR, rounds: int = 8):
    """(mesh, n): the curved mesh with every tetrahedron whose det J ratio (detj_ratios) is below floor made less
    curved: the offsets of its mid-edge nodes from the straight midpoints are scaled by 3/4, 1/2, 1/4, then 0
    (straight), one step per round, while it stays below floor; an edge of several such tetrahedra takes the smallest
    scale, and a neighbour sharing such an edge is checked again in the next round. n: the number of tetrahedra
    changed. A coarse cell on a tight curve folds (FINAL Air 1 + 4 + 5 at h 50 mm: 20 of 22786 tetrahedra with det J
    ratio <= 0, down to -0.60 at a node and -0.23 at an assembly quadrature point); the scaled offsets keep most of
    the curve, so the port end areas stay near the CAD (there 31 tetrahedra changed, the port end area -0.005 %
    against the CAD; design 1.8)."""
    from skfem import MeshTet2
    if not is_curved(mesh):
        return mesh, 0
    nv = mesh.nvertices
    P = mesh.doflocs[:, :nv]
    straight = 0.5 * (P[:, mesh.edges[0]] + P[:, mesh.edges[1]])     # (3, nedges) the straight midpoints
    off = mesh.doflocs[:, nv:] - straight                             # the curved offsets
    scale = np.ones(mesh.nedges)
    step = np.zeros(mesh.nelements, int)                              # the tetrahedra's steps 0 .. 4
    cur = mesh
    for _ in range(rounds):
        bad = np.nonzero(detj_ratios(cur) < floor)[0]
        bad = bad[step[bad] < 4]
        if not len(bad):
            break
        step[bad] += 1
        e = cur.t2e[:, bad]                                           # (6, nbad) their edges
        np.minimum.at(scale, e.ravel(), np.broadcast_to(1 - step[bad] / 4, e.shape).ravel())   # (an edge of two
        # bad tetrahedra at different steps takes the smaller scale; scale[e] = min(...) kept the last write only)
        cur = MeshTet2(np.hstack([P, straight + off * scale]), mesh.t)
    return cur, int((step > 0).sum())


def _wall_surfaces(model: StepModel, region: str) -> list[int]:
    """The boundary faces of a region that are not caps (a port bore's tube wall), by their current tags."""
    v = model.regions.get(region)
    if v is None:
        return []
    capf = {abs(t) for c in model.caps.values() for t in c.info.get("fragments", [c.tag])}
    return sorted({abs(t) for d, t in gmsh.model.getBoundary([(3, v.tag)], oriented=False) if d == 2} - capf)


RIM = "rim"
RIM_GROW = 2.0                # a rim refinement reaches h over RIM_GROW (h - size): a slope of 1 / RIM_GROW


def _refine(model: StepModel, refine, h: float, wall_refine=None, thin=None) -> float | None:
    """Finer cells near given caps only: refine = [(cap name, cell size there, m)] or [(cap, size, reach, m)]. With
    two entries the size grows from that near the cap to h over 6 cells of h; with a reach, the size holds within the
    reach of the cap (its face and its rim curves) and grows to h over 4 cells of h beyond it; (cap, size, reach, RIM):
    within the reach of the cap's rim curves only, growing to h at a slope of 1/2. wall_refine = [(region,
    size, grow)]: the region's non-cap walls (a round port's tube) get cells of that size, growing to h within `grow`
    of them (a circle there gets 2 pi r / size elements without a global curvature rule); a cap name in its place: the
    cap's rim curves. thin: thin_spots, Ball fields there (_thin_fields, B-185). Returns the smallest size (for the
    minimum mesh size)."""
    small = None
    fields = _thin_fields(thin, h) if thin else []
    if thin:
        small = min(float(x[3]) for x in thin)
    for region, hl, grow in wall_refine or []:
        cap = model.caps.get(region)                      # a cap: its rim curves only (a round terminal whose
        if cap is not None:                               # bore is not meshed)
            capf = cap_faces(cap)
            rim = sorted({abs(c) for s_ in capf for _, c in gmsh.model.getBoundary([(2, s_)], oriented=False)})
            surfs = []
        else:
            surfs = _wall_surfaces(model, region)
            rim = sorted({abs(c) for s_ in surfs for _, c in gmsh.model.getBoundary([(2, s_)], oriented=False)})
        if not (surfs or rim) or hl >= h:
            continue
        f = gmsh.model.mesh.field
        d = f.add("Distance")
        if surfs:
            f.setNumbers(d, "SurfacesList", surfs)
        if rim:                                           # (the circles themselves: the distance to the sampled
            f.setNumbers(d, "CurvesList", rim)            # surface alone is up to half a sample spacing off)
        f.setNumber(d, "Sampling", 100)
        th = f.add("Threshold")
        f.setNumber(th, "InField", d)
        f.setNumber(th, "SizeMin", hl / MM)
        f.setNumber(th, "SizeMax", h / MM)
        f.setNumber(th, "DistMin", hl / MM)               # (the size holds within one cell of the wall)
        f.setNumber(th, "DistMax", (hl + grow) / MM)
        fields.append(th)
        small = hl if small is None else min(small, hl)
    for item in refine or []:
        name, hl = item[0], item[1]
        reach = item[2] if len(item) > 2 else None
        cap = model.caps.get(name)
        if cap is None or hl >= h:
            continue
        surfs = cap_faces(cap)
        if not surfs:
            continue
        f = gmsh.model.mesh.field
        if len(item) > 3 and item[3] == RIM:              # the cap's rim curves only (a sharp port mouth): the size
            rim = sorted({abs(c) for s_ in surfs for _, c in gmsh.model.getBoundary([(2, s_)], oriented=False)})
            if not rim:                                   # holds within the reach and grows to h at a slope of 1/2
                continue
            d = f.add("Distance")
            f.setNumbers(d, "CurvesList", rim)
            f.setNumber(d, "Sampling", 100)
            th = f.add("Threshold")
            f.setNumber(th, "InField", d)
            f.setNumber(th, "SizeMin", hl / MM)
            f.setNumber(th, "SizeMax", h / MM)
            f.setNumber(th, "DistMin", reach / MM)
            f.setNumber(th, "DistMax", (reach + RIM_GROW * (h - hl)) / MM)
            fields.append(th)
            small = hl if small is None else min(small, hl)
            continue
        d = f.add("Distance")
        f.setNumbers(d, "SurfacesList", surfs)
        if reach is not None:
            rim = sorted({abs(c) for s_ in surfs for _, c in gmsh.model.getBoundary([(2, s_)], oriented=False)})
            if rim:
                f.setNumbers(d, "CurvesList", rim)
            f.setNumber(d, "Sampling", 40)
        th = f.add("Threshold")
        f.setNumber(th, "InField", d)
        f.setNumber(th, "SizeMin", hl / MM)
        f.setNumber(th, "SizeMax", h / MM)
        f.setNumber(th, "DistMin", (2 * hl if reach is None else reach) / MM)
        f.setNumber(th, "DistMax", (6 * h if reach is None else reach + 4 * h) / MM)
        fields.append(th)
        small = hl if small is None else min(small, hl)
    if fields:
        f = gmsh.model.mesh.field
        mn = f.add("Min")
        f.setNumbers(mn, "FieldsList", fields)
        f.setAsBackgroundMesh(mn)
    return small


DIAPHRAGM_SIZE, DIAPHRAGM_REACH = 0.5, 1.5    # cells a/2 within 1.5 a of a diaphragm of equivalent radius a


def diaphragm_refine(model: StepModel, caps, h: float, size: float = DIAPHRAGM_SIZE,
                     reach: float = DIAPHRAGM_REACH) -> list[tuple[str, float, float]]:
    """The refinement rule near driver diaphragms (the air mass of the piston near field converges from below):
    [(cap, size a, reach a)] with a = sqrt(A / pi) of each cap, for `mesh_regions(refine=...)`; caps whose size
    would not be below h are left out."""
    out = []
    for name in caps:
        cap = model.caps.get(name)
        if cap is None:
            continue
        a = float(np.sqrt(max(cap.area, 0.0) / np.pi))
        if size * a < h:
            out.append((name, size * a, reach * a))
    return out


def crossing_text(log: list[str]) -> str:
    """Where a failed 3D mesh came from, read from the gmsh log: the faces whose edges cross in their 1D mesh (gmsh
    "intersections in the 1D mesh (curves ...)"), their place (mm, the model's frame) and size. B-093: two nearly
    coincident edges of a sliver face (a tube 0.01 mm off its hole's axis) cross, the surface mesh is invalid and the
    volume mesher stops with "PLC Error: A segment and a facet intersect". '' when the log names none."""
    import re
    found, face = {}, None
    for line in log:
        m = re.search(r"Meshing surface (\d+)", line)
        if m:
            face = int(m.group(1))
        m = re.search(r"intersections in the 1D mesh \(curves ([0-9 ]+)\)", line)
        if m and face is not None:
            found.setdefault(face, set()).update(int(x) for x in m.group(1).split())
    out = []
    for f, curves in found.items():
        try:
            b = np.array([gmsh.model.getBoundingBox(1, c) for c in curves])
            lo, hi = b[:, :3].min(0), b[:, 3:].max(0)
            area = gmsh.model.occ.getMass(2, f)
        except Exception:                                # noqa: BLE001 - the entity is gone: name it only
            out.append(f"face {f}")
            continue
        c = (lo + hi) / 2
        out.append(f"a {gmsh.model.getType(2, f).lower()} face of {area:.3g} mm² at "
                   f"({', '.join(f'{x:.1f}' for x in c)}) mm, {np.ptp(np.c_[lo, hi], axis=1).max():.0f} mm across")
    if not out:
        return ""
    return (". The surface mesh crosses itself on " + ", ".join(out[:3]) + ". Align or merge the parts there in the "
            "CAD. Nearly coincident edges about 0.01 mm apart cause it, such as a tube off its hole's axis.")


def _drop(model: StepModel, vols, kept_model: bool) -> None:
    """The volumes not meshed out of the way: removed from the CAD for good, or, on a kept model, from the gmsh model
    only (its CAD still holds them and `kept` brings them back)."""
    if kept_model:
        gmsh.model.removeEntities(vols, recursive=True)
    else:
        model.occ.remove(vols, recursive=True)
        model.occ.synchronize()


@contextmanager
def kept(model: StepModel, keep: bool = True):
    """With keep: the model put back afterwards as it was before the mesh, for the next mesh on the same build. The
    mesh, size fields and embedded faces are cleared, the volumes removed for the mesh come back, the entities the
    mesh added are removed and the CAD tag counters restored. If the model is not as before, model.changed is set.
    A section mesh (mesh_section) on it is the mesh of a model built afresh, node for node: every volume is out of
    that mesh (TL_box, the large model, 6x6.5). A 3D mesh is not always: removed from the gmsh model only, the other volumes leave
    the model's state slightly different, and the entities brought back join their neighbours' adjacency lists at the
    end. Bandpass_box's port: 639 tetrahedra against 651 even as the first mesh, the large model's Air 3 after Air 2: 20 of 61,294
    differ. Tier 1 therefore builds the model afresh for each 3D mesh (tier1._open, lean)."""
    if not keep:
        yield
        return
    o = model.occ
    before = sorted(gmsh.model.getEntities())
    counters = [o.getMaxTag(d) for d in range(4)]
    try:
        yield
    finally:
        gmsh.model.mesh.clear()
        for f in gmsh.model.mesh.field.list():
            gmsh.model.mesh.field.remove(f)
        gmsh.model.mesh.removeEmbedded(gmsh.model.getEntities(3))
        o.synchronize()                                  # the volumes removed for the mesh: back from the CAD
        new = sorted(set(gmsh.model.getEntities()) - set(before), key=lambda e: -e[0])
        if new:                                          # a section's plane, pieces and traces
            o.remove(new)
            o.synchronize()
        for d, n in enumerate(counters):
            o.setMaxTag(d, n)
        if sorted(gmsh.model.getEntities()) != before:
            model.changed = True


def mesh_regions(model: StepModel, regions: list[str], h: float, hmin: float | None = None, curvature: int = 12,
                 caps: list[str] | None = None, walls: list[str] | None = None, refine=None,
                 face_groups: dict[str, list[int]] | None = None, wall_refine=None, geometry_order: int = 1,
                 thin=None, again: bool = False, keep_model: bool = False) -> MeshData:
    """Tetrahedral mesh of the named regions (element size h in m). Facets grouped by cap name; caps in `walls`
    lie inside a region (a diaphragm in a tapped horn) and are embedded so the mesh conforms to them (a cap that is
    already an inner face of the region, as a fragment leaves it, conforms anyway). The facets of a cap between two
    meshed regions or inside one are inner facets (two tetrahedra): fem_split.split_diaphragms separates their two
    sides. `refine` [(cap, size)] or [(cap, size, reach)] makes the cells finer near those caps only (a narrow end
    does not size the whole line; diaphragm_refine gives the driver rule). `wall_refine` [(region, size, grow)]: the
    region's non-cap walls at that size (_refine). `face_groups` {name: [surface tags]}: facet groups on model faces
    (a 3D-modelled driver's cone), by the current (fragmented) tags. geometry_order 2: curved tetrahedra (gmsh
    setOrder(2), mid-edge nodes on the CAD; a MeshTet2, isoparametric with ElementTetP2); stats["min_detj"] the
    smallest Jacobian determinant against the straight tetrahedron's (> 0: no inverted element), after the
    tetrahedra below DETJ_FLOOR are made less curved (straighten_inverted; stats["straightened"] their number).
    It removes the other volumes from the model for good (`kept` says why it cannot put them back). thin: thin_spots of
    an earlier mesh of the same regions, finer cells there (B-185). again: the same regions meshed again on the same
    model (the thin-gap passes, one build): the old mesh and size fields cleared, the volumes and embedded walls kept
    as the first call left them. keep_model: the model put back afterwards (`kept`) for the next mesh on it, the other
    volumes removed from the gmsh model only: Check paths meshes each line space on one build (B-174). A mesh on a
    kept model can differ from a fresh one in a few cells."""
    with kept(model, keep_model):
        return _mesh_regions(model, regions, h, hmin, curvature, caps, walls, refine, face_groups, wall_refine,
                             geometry_order, thin, keep_model, again)


TWIN_MM = 1e-4                       # mm: two curves whose middles lie this close lie on each other
TWIN_EDGES = "Mesh edges from different curves share nodes"   # as gmsh says it when curving such a mesh


def twin_curves() -> list[tuple[int, int]]:
    """Pairs of curves between the same two points that lie on each other (B-286). BANDPASS2: a brace's edge lies
    exactly in the corner of a 0.5 mm groove of the same body, one line held by two edges of the solid. Two arcs of
    one circle share their end points too, but not their middles: they are not twins."""
    seen, out = {}, []
    for _, c in gmsh.model.getEntities(1):
        pts = gmsh.model.getAdjacencies(1, c)[1]
        if len(pts) != 2:
            continue
        key = tuple(sorted(int(p) for p in pts))
        if key in seen:
            lo, hi = gmsh.model.getParametrizationBounds(1, c)
            mid = gmsh.model.getValue(1, c, [(lo[0] + hi[0]) / 2])
            for o in seen[key]:
                try:
                    cp, _ = gmsh.model.getClosestPoint(1, o, mid)
                except Exception:                        # noqa: BLE001 - no projection (BASIC_BOX_2): not a twin
                    continue
                if np.linalg.norm(np.subtract(cp, mid)) < TWIN_MM:
                    out.append((o, c))
        seen.setdefault(key, []).append(c)
    return out


def _one_segment_twins() -> int:
    """Twin curves (twin_curves) meshed as one segment each, so the two hold one mesh edge between the same two
    nodes. Split, each into its own nodes at the same points, the volume mesher finds a segment crossing a facet
    (B-286). A curved mesh cannot hold one mesh edge on two curves: the caller meshes such a model with straight
    elements. Returns the curves set. A model without twins is meshed as before."""
    done = set()
    for pair in twin_curves():
        for c in pair:
            if c not in done:
                gmsh.model.mesh.setTransfiniteCurve(c, 2)
                done.add(c)
    return len(done)


def _mesh_regions(model, regions, h, hmin, curvature, caps, walls, refine, face_groups, wall_refine, geometry_order,
                  thin, kept_model, again=False) -> MeshData:
    keep = {model.regions[x].tag: r for r in regions   # "Air 1 + Air 2": the spaces of a split chamber as one (B-122)
            for x in ([r] if r in model.regions else r.split(" + "))}
    if again:
        gmsh.model.mesh.clear()
        for t in gmsh.model.mesh.field.list():
            gmsh.model.mesh.field.remove(t)
    else:
        _drop(model, [(3, v) for v in model.air if v not in keep], kept_model)
    for name in [] if again else walls or []:
        faces = cap_faces(model.caps[name])
        for v in keep:
            if name not in model.regions[keep[v]].caps:
                gmsh.model.mesh.embed(2, faces, 3, v)
    caps = list(caps or []) + [w for w in walls or [] if w not in (caps or [])]
    small = _refine(model, refine, h, wall_refine, thin)
    _set_sizes(h, min(hmin if hmin is not None else h / 2, small / 2) if small else hmin, curvature)
    if _one_segment_twins() and geometry_order == 2:
        raise RuntimeError(TWIN_EDGES)                   # (tier2: meshed again with straight elements)
    t0 = time.time()
    gmsh.logger.start()
    try:
        gmsh.model.mesh.generate(3)
    except Exception as e:                               # B-093: say where the surface mesh crosses itself
        raise RuntimeError(f"{e}{crossing_text(gmsh.logger.get())}") from e
    finally:
        gmsh.logger.stop()
    q = None
    if geometry_order == 2:
        q = _quality([v for v in keep])                   # (of the straight mesh: the curved one is rated by min_detj)
        gmsh.model.mesh.setOrder(2)
    tmesh = time.time() - t0
    idx, xyz = _node_index()
    npe = 10 if geometry_order == 2 else 4
    T, lab, mids = [], [], []
    for v, name in keep.items():
        _, et, en = gmsh.model.mesh.getElements(3, v)
        E = idx[en[0].astype(int)].reshape(-1, npe)
        T.append(E[:, :4])
        if npe == 10:
            mids.append(E[:, GMSH_TET10_EDGES])
        lab += [name] * len(T[-1])
    if q is None:
        q = _quality([v for v in keep])
    T = np.vstack(T)
    lab = np.array(lab)
    rep = np.arange(len(xyz))
    welded = 0
    if npe == 4:                                         # (a curved mesh keeps its nodes: mid-edge nodes on the CAD)
        T, kept_rows, rep = _weld(xyz, T)
        welded = int((~kept_rows).sum())
        lab = lab[kept_rows]
    M = np.vstack(mids) if npe == 10 else None           # (ne, 6) gmsh node indices

    def held():                                          # B-384: the triangles of the caps and face groups
        out = set()
        for s in [t for n in caps or [] for t in cap_faces(model.caps[n])] + [t for g in (face_groups or {}).values()
                                                                              for t in g]:
            _, _, en = gmsh.model.mesh.getElements(2, s)
            if len(en) and len(en[0]):
                tri = rep[idx[en[0].astype(int)].reshape(-1, 6 if npe == 10 else 3)[:, :3]]
                out |= set(map(tuple, np.sort(tri, axis=1).tolist()))
        return out
    layer = flat_layers(xyz, T, held)
    if layer.any():                                      # B-384: flat tetrahedra lying on a wall, no volume
        T, lab = T[~layer], lab[~layer]
        M = M[~layer] if M is not None else None
    pts, rm = _compact(xyz, T)
    mesh = MeshTet(pts.T * MM, rm[T].T)
    stats = dict(n_elements=mesh.nelements, n_nodes=mesh.nvertices, qmin=float(q.min()), qmean=float(q.mean()),
                 t_mesh=tmesh, h=h, flat=int(flat_mask(mesh).sum()), welded=welded, flat_dropped=int(layer.sum()))
    if npe == 10:
        mesh, nstr = straighten_inverted(curved_mesh(mesh.p, mesh.t, np.transpose(xyz[M] * MM, (2, 1, 0))))
        stats.update(geometry_order=2, min_detj=min_detj(mesh), straightened=nstr)
    md = MeshData(mesh, {n: np.where(lab == n)[0] for n in regions}, {}, stats)
    lookup = _facet_lookup(mesh.facets)

    def on_surfaces(surfs):
        tri = []
        for s in surfs:
            _, _, en = gmsh.model.mesh.getElements(2, s)
            if len(en) and len(en[0]):
                tri.append(rm[rep[idx[en[0].astype(int)].reshape(-1, 6 if npe == 10 else 3)[:, :3]]])
        if not tri:
            return np.array([], int)
        tri = np.vstack(tri)
        return np.array([lookup[tuple(sorted(t))] for t in tri if tuple(sorted(t)) in lookup], int)
    for name in caps or []:
        cap = model.caps[name]
        md.facets[name] = on_surfaces(cap_faces(cap))
    for name, tags in (face_groups or {}).items():
        md.facets[name] = on_surfaces(tags)
    return md


def mesh_section(model: StepModel, regions: list[str] | None, axis: int, value: float, h: float,
                 hmin: float | None = None, caps: list[str] | None = None, walls: list[str] | None = None,
                 keep: bool = False, fill=()) -> MeshData:
    """Triangle mesh of the plane section `x[axis] = value` (m) through the named regions (None: all air).

    Edges of the section that lie on a cap are grouped under the cap's name.  Caps in `walls` lie inside the
    air (a diaphragm in a tapped horn): their trace on the plane is embedded in the section as a line, so the
    mesh has edges there (grouped under the cap's name too). The in-plane coordinates are the two remaining axes
    in increasing order.
    keep: the model is put back as it was afterwards (`kept`): the plane, its pieces and the traces removed.
    fill: bodies cut from the air inside these regions (StepModel.inner_bodies: dict(start, axis, radius, length), SI)
    meshed as air: the section without their holes (the caller takes their depth out, tier1._section_mesh).
    """
    with kept(model, keep):
        return _mesh_section(model, regions, axis, value, h, hmin, caps, walls, keep, fill)


def _mesh_section(model, regions, axis, value, h, hmin, caps, walls, kept_model, fill=()) -> MeshData:
    o = model.occ
    vols = model.air if regions is None else [model.regions[x].tag for r in regions   # "Air 1 + Air 2": a line's
                                              for x in ([r] if r in model.regions else r.split(" + "))]   # parts (B-135)
    plugs = []
    b = model.bbox_mm
    for bd in fill or ():                        # the body's own space, put back for the section only
        c = np.asarray(bd["start"], float) / MM
        a = np.asarray(bd["axis"], float) * bd["length"] / MM
        if bd.get("slab"):                       # B-308: a cut-out bore's slot across the whole depth, so the
            e = np.zeros(3)                      # section holds it wherever the bore lies along the axis (its
            e[axis] = 1.0                        # share of the depth: tier1.section_thickness)
            t = np.cross(a / np.linalg.norm(a), e)
            t = t * bd["radius"] / MM / (np.linalg.norm(t) or 1.0)
            c0 = c.copy()
            c0[axis] = b[axis] - 10.0
            pts = [o.addPoint(*q) for q in (c0 - t, c0 + t, c0 + t + a, c0 - t + a)]
            loop = o.addCurveLoop([o.addLine(pts[i], pts[(i + 1) % 4]) for i in range(4)])
            ex = o.extrude([(2, o.addPlaneSurface([loop]))], *(e * (b[axis + 3] - b[axis] + 20.0)))
            plugs.append(next(tg for d, tg in ex if d == 3))
            continue
        plugs.append(o.addCylinder(*c, *a, bd["radius"] / MM))
    if plugs:
        o.synchronize()
    pad = 10.0
    ax = [i for i in range(3) if i != axis]
    lo = [b[i] - pad for i in range(3)]
    hi = [b[i + 3] + pad for i in range(3)]
    lo[axis] = value / MM
    u, v = ax
    if axis == 2:
        pl = o.addRectangle(lo[0], lo[1], lo[2], hi[0] - lo[0], hi[1] - lo[1])
    else:                                        # (x, y, 0) of a rectangle -> the plane x[axis] = value
        pl = o.addRectangle(0, 0, 0, hi[u] - lo[u], hi[v] - lo[v])
        T = np.zeros((3, 4))
        T[u, 0], T[v, 1] = 1.0, 1.0
        T[u, 3], T[v, 3], T[axis, 3] = lo[u], lo[v], lo[axis]
        o.affineTransform([(2, pl)], T.ravel().tolist())
    sec, _ = o.intersect([(2, pl)], [(3, v) for v in vols + plugs], removeObject=True, removeTool=False)
    o.synchronize()
    sec = [t for d, t in sec if d == 2]           # (the plugs' pieces join the air's in the fragment below)
    traces = {}
    for name in walls or []:                    # the trace of an inner (planar) surface on the plane: lines to embed
        cap = model.caps[name]
        edges = {abs(c) for f in cap_faces(cap)
                 for _, c in gmsh.model.getBoundary([(2, f)], oriented=False)}
        pts = []
        for c in edges:
            P = model._curve_points(c, 400)
            d = P[:, axis] - value / MM
            on = np.abs(d) < 1e-6                         # a sample on the plane (a circle's seam often is: B13,
            pts.extend(P[on])                             # the crossing there was missed and the diaphragm leaked)
            dd = np.where(on, 0.0, d)
            for i in np.nonzero(np.sign(dd[:-1]) * np.sign(dd[1:]) < 0)[0]:
                w = d[i] / (d[i] - d[i + 1])
                pts.append(P[i] + w * (P[i + 1] - P[i]))
        if pts:                                           # one point per crossing (a closed curve's seam is
            uniq = []                                     # sampled twice)
            for q in pts:
                if all(np.linalg.norm(q - r_) > 0.5 for r_ in uniq):
                    uniq.append(q)
            pts = uniq
        traces[name] = []
        if len(pts) >= 2:
            pts = np.array(pts)
            u = pts[np.argmax(np.linalg.norm(pts - pts[0], axis=1))] - pts[0]
            pts = pts[np.argsort((pts - pts[0]) @ u)]
            for q0, q1 in zip(pts[0::2], pts[1::2]):
                q0, q1 = q0.copy(), q1.copy()
                q0[axis] = q1[axis] = value / MM
                e = (q1 - q0) / max(np.linalg.norm(q1 - q0), 1e-12)
                q0, q1 = q0 - e, q1 + e                 # 1 mm past the rim: the fragment cuts it at the walls
                if np.linalg.norm(q1 - q0) > 2 + 1e-6:
                    traces[name].append(o.addLine(o.addPoint(*q0), o.addPoint(*q1)))
        o.synchronize()
    tools = [(1, c) for cs in traces.values() for c in cs]
    edge_cap = {}
    if len(sec) > 1 or tools:   # pieces from neighbouring regions must share nodes along their common edges
        n_obj = len(sec)
        out, omap = o.fragment([(2, s) for s in sec], tools)
        o.synchronize()
        sec = [t for d, t in out if d == 2]
        for (dim, c0), m_ in zip(tools, omap[n_obj:]):
            name = next(n for n, cs in traces.items() if c0 in cs)
            for d_, c in m_:
                if d_ == 1:
                    edge_cap[c] = name
    # classify section edges on caps while the caps still exist
    for name in caps or []:
        cap = model.caps[name]
        surfs = cap_faces(cap)
        for s in sec:
            for _, c in gmsh.model.getBoundary([(2, s)], oriented=False):
                c = abs(c)
                lo_, hi_ = gmsh.model.getParametrizationBounds(1, c)
                mid = gmsh.model.getValue(1, c, [(lo_[0] + hi_[0]) / 2])
                if any(point_on_face(sf, mid) for sf in surfs):
                    edge_cap[c] = name
    _drop(model, [(3, v) for v in model.air + plugs], kept_model)
    _set_sizes(h, hmin, 0)
    t0 = time.time()
    gmsh.model.mesh.generate(2)
    tmesh = time.time() - t0
    idx, xyz = _node_index()
    T = np.vstack([idx[gmsh.model.mesh.getElements(2, s)[2][0].astype(int)].reshape(-1, 3) for s in sec])
    pts, rm = _compact(xyz, T)
    mesh = MeshTri(pts[:, ax].T * MM, rm[T].T)
    md = MeshData(mesh, {}, {}, dict(n_elements=mesh.nelements, n_nodes=mesh.nvertices, t_mesh=tmesh, h=h,
                                       plane=(axis, value)))
    lookup = _facet_lookup(mesh.facets)
    groups: dict[str, list] = {}
    for c, name in edge_cap.items():
        _, _, en = gmsh.model.mesh.getElements(1, c)
        if len(en):
            for e in rm[idx[en[0].astype(int)]].reshape(-1, 2):
                k = tuple(sorted(e))
                if k in lookup:
                    groups.setdefault(name, []).append(lookup[k])
    md.facets = {k: np.array(sorted(set(v))) for k, v in groups.items()}
    return md
