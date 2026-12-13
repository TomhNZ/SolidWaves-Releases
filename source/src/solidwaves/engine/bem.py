"""Tier 2 exterior: boundary-element model of the outer skin (bempp-cl), reduced to terminals.

Direct formulation for the exterior Helmholtz problem on the closed skin Gamma:
    (1/2 I - K) p = -V g,   g = dp/dn on Gamma (prescribed from the terminal volume velocities)
with P1 (continuous) pressure and DP0 (piecewise constant) Neumann data.  Field pressure follows from
the representation formula p(x) = (D p)(x) - (S g)(x).  A rigid floor or wall is modelled by the image
of the whole skin; terminal averages use the physical half only.

bempp-cl uses e^{-i w t}; results are conjugated to the engine convention e^{+j w t}.
Above the first interior eigenfrequency of the skin this formulation can fail at isolated (irregular)
frequencies; Burton-Miller is planned for the high-frequency phase.

References
  T. Betcke, M. W. Scroggs, "Bempp-cl", JOSS 6(59), 2021.
  A. J. Burton, G. F. Miller, Proc. R. Soc. A 323, 1971.
"""
from __future__ import annotations

from dataclasses import dataclass

import gmsh
import numpy as np

from .geometry import MM, Opening, _perp
from .medium import AIR, Air
from .radiation import Mirror


@dataclass
class SurfaceMesh:
    vertices: np.ndarray        # 3 x nv [m]
    elements: np.ndarray        # 3 x ne
    domains: np.ndarray         # ne, index into names
    names: list
    physical: np.ndarray        # ne bool: False for image elements

    @property
    def n_elements(self) -> int:
        return self.elements.shape[1]


def _patch(occ, op: Opening):
    c = np.asarray(op.centre) / MM
    n = np.asarray(op.normal, float)
    if op.shape.startswith("circular"):
        r = op.size[0] / 2 / MM
        return occ.addDisk(*c, r, r, zAxis=list(n), xAxis=list(_perp(n)))
    k = int(np.argmax(np.abs(n)))
    a, b = [i for i in range(3) if i != k]
    ea, eb = np.zeros(3), np.zeros(3)
    ea[a], eb[b] = op.size[0] / 2 / MM, op.size[1] / 2 / MM
    pts = [occ.addPoint(*(c + sa * ea + sb * eb)) for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    lines = [occ.addLine(pts[i], pts[(i + 1) % 4]) for i in range(4)]
    return occ.addPlaneSurface([occ.addCurveLoop(lines)])


def _mirror_opening(op: Opening, m: Mirror) -> Opening:
    n = np.array(op.normal, float)
    n[m.axis] = -n[m.axis]
    return Opening(op.face, op.area, m.image(op.centre), n, op.shape, op.size)


def box_skin(bbox, patches: dict[str, Opening], h: float, mirror: Mirror | None = None) -> SurfaceMesh:
    """Triangulated outer skin of an axis-aligned box (bbox in m) with the openings imprinted as terminals."""
    own = not gmsh.isInitialized()
    if own:
        gmsh.initialize(readConfigFiles=False)
        gmsh.option.setNumber("General.Terminal", 0)
    prev = gmsh.model.getCurrent() if not own else None
    gmsh.model.add("skin")
    try:
        o = gmsh.model.occ
        lo, hi = np.array(bbox[:3], float), np.array(bbox[3:], float)
        items = [(n, op) for n, op in patches.items()]
        if mirror is not None:
            ax = mirror.axis
            if np.isclose(lo[ax], mirror.value):
                lo[ax] = 2 * mirror.value - hi[ax]
            elif np.isclose(hi[ax], mirror.value):
                hi[ax] = 2 * mirror.value - lo[ax]
            else:
                raise NotImplementedError("image skin is only built for a box standing on the mirror plane")
            items += [(n, _mirror_opening(op, mirror)) for n, op in patches.items()]
        box = o.addBox(*(lo / MM), *((hi - lo) / MM))
        tools = [(n, _patch(o, op)) for n, op in items]
        out, omap = o.fragment([(3, box)], [(2, t) for _, t in tools])
        o.synchronize()
        groups = {n: [] for n in ["wall"] + list(patches)}
        for (n, _), mp in zip(tools, omap[1:]):
            groups[n] += [t for d, t in mp if d == 2]
        vol = [t for d, t in out if d == 3][0]
        allf = [abs(t) for _, t in gmsh.model.getBoundary([(3, vol)], oriented=False)]
        used = sum((groups[n] for n in patches), [])
        groups["wall"] = [f for f in allf if f not in used]
        gmsh.option.setNumber("Mesh.MeshSizeMax", h / MM)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h / 2 / MM)
        gmsh.model.mesh.generate(2)
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        xyz = xyz.reshape(-1, 3)
        idx = np.zeros(int(tags.max()) + 1, int)
        idx[tags.astype(int)] = np.arange(len(tags))
        E, D = [], []
        names = list(groups)
        for di, n in enumerate(names):
            for s in groups[n]:
                _, _, en = gmsh.model.mesh.getElements(2, s)
                tri = idx[en[0].astype(int)].reshape(-1, 3)
                E.append(tri)
                D += [di] * len(tri)
    finally:
        gmsh.model.remove()
        if own:
            gmsh.finalize()
        elif prev:
            gmsh.model.setCurrent(prev)
    E = np.vstack(E)
    P = xyz[E]
    centre = (lo + hi) / 2 / MM
    nrm = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    flip = np.einsum("ij,ij->i", nrm, P.mean(1) - centre) < 0      # outward normals (box is convex)
    E[flip] = E[flip][:, [0, 2, 1]]
    usedv = np.unique(E)
    rm = -np.ones(len(xyz), int)
    rm[usedv] = np.arange(len(usedv))
    V = xyz[usedv].T * MM
    E = rm[E].T
    cen = V[:, E].mean(1)
    phys = np.ones(E.shape[1], bool)
    if mirror is not None:
        orig = (np.array(bbox[:3]) + np.array(bbox[3:])) / 2
        side = np.sign(orig[mirror.axis] - mirror.value)
        phys = (cen[mirror.axis] - mirror.value) * side > 0
    return SurfaceMesh(V, E, np.array(D, dtype=np.uint32), names, phys)


class Exterior:
    def __init__(self, skin: SurfaceMesh, terminals: list[str], air: Air = AIR):
        import bempp_cl.api as bempp
        from bempp_cl.api.operators.boundary import sparse
        self.bempp = bempp
        self.skin, self.terminals, self.air = skin, list(terminals), air
        self.grid = bempp.Grid(skin.vertices.copy(), skin.elements.copy(), domain_indices=skin.domains.copy())
        self.p1 = bempp.function_space(self.grid, "P", 1)
        self.dp0 = bempp.function_space(self.grid, "DP", 0)
        self.M = sparse.identity(self.p1, self.p1, self.p1).weak_form().to_dense()
        v, e = skin.vertices, skin.elements
        self.tri_area = 0.5 * np.linalg.norm(np.cross(v[:, e[1]] - v[:, e[0]], v[:, e[2]] - v[:, e[0]], axis=0), axis=0)
        self.mask, self.W, self.A = {}, {}, {}
        for t in self.terminals:
            msk = skin.domains == skin.names.index(t)
            phys = msk & skin.physical
            w = np.zeros(v.shape[1])
            np.add.at(w, e[:, phys].ravel(), np.repeat(self.tri_area[phys] / 3, 3))
            self.mask[t], self.W[t], self.A[t] = msk, w, float(self.tri_area[phys].sum())

    @property
    def n_dofs(self) -> int:
        return self.p1.global_dof_count

    def solve(self, f: float, points=None):
        """Terminal impedance matrix Z and transfer functions H (pressure per unit volume velocity) at points."""
        from bempp_cl.api.operators.boundary import helmholtz as hb
        from bempp_cl.api.operators.potential import helmholtz as hp
        bempp = self.bempp
        w = 2 * np.pi * f
        k = w / self.air.c
        K = hb.double_layer(self.p1, self.p1, self.p1, k).weak_form().to_dense()
        V = hb.single_layer(self.dp0, self.p1, self.p1, k).weak_form().to_dense()
        G = np.zeros((self.skin.n_elements, len(self.terminals)), complex)
        for j, t in enumerate(self.terminals):
            G[self.mask[t], j] = 1j * w * self.air.rho / self.A[t]
        P = np.linalg.solve(0.5 * self.M - K, -(V @ G))
        Z = np.array([[self.W[ti] @ P[:, j] / self.A[ti] for j in range(len(self.terminals))] for ti in self.terminals])
        H = None
        if points is not None:
            pts = np.asarray(points, float)
            Dp = hp.double_layer(self.p1, pts, k)
            Sp = hp.single_layer(self.dp0, pts, k)
            H = np.array([(Dp * bempp.GridFunction(self.p1, coefficients=P[:, j])
                           - Sp * bempp.GridFunction(self.dp0, coefficients=G[:, j]))[0]
                          for j in range(len(self.terminals))])
            H = np.conj(H)
        return np.conj(Z), H
