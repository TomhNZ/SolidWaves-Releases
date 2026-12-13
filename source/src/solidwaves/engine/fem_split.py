"""Split a tetrahedral mesh along driver diaphragms (Tier 2 step 2: the whole interior as one FEM per component).

A diaphragm (driver or passive radiator cut-out) with air on both sides inside one FEM component is a set of inner
facets. Its nodes are duplicated so the pressure may jump across it: the front lip and the rear lip become two
boundary facet groups, "<name>:front" and "<name>:rear", the two terminals of the driver. A cap with role "cap"
inside a component is split the same way but gets no terminal (a wall).

Which tetrahedra take the copy of a node is decided by topology, not by a plane: the tetrahedra around a cut node are
grouped into fans (two join when they share a face through the node that is not a cut facet). One fan keeps the
node, every other fan separated from it by cut facets gets its own copy. A node whose tetrahedra form one fan stays
joined: a crack tip in free air, where the air passes round the edge of the cap (counted as rim_open).

The front / rear side of each cut facet: by region labels when the cap lies between a front and a rear region, else
per facet by its own plane, the normals oriented consistently over the cut surface and each piece signed by the cap's
front normal (front_sign), so cones, curved caps and facets at right angles to the normal (a step, a dish rim) are
labelled right (a plain per-facet sign mislabels the latter).

Facet groups are carried as (tetrahedron, local face) pairs and rebuilt from the new connectivity: the two lips of a
split have the same coordinates, so coordinate keys cannot tell them apart. P2 edge DOFs split with the nodes
(skfem builds edges from node pairs). Tetrahedra keep their index, so the region labels stay valid.

A curved (second-order) mesh (meshing.curved_mesh) is split on its vertices; every tetrahedron keeps its mid-edge
nodes (meshing.curve_like), so the two lips of a cut are the same curved facets. Areas and volumes of a curved mesh
are integrated on the curved geometry (geometric_areas, tet_volumes); the front = rear check stays on the vertices.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from skfem import MeshTet

from .meshing import MeshData, curve_like, facet_mapping, is_curved, vertices

WALL_SHARE_MAX = 0.05     # a cut with more of its area on a wall is refused: the diaphragm cannot move
AREA_CAD_WARN = 0.03      # |A_mesh - A_CAD| / A_CAD above this: a warning (rim polygon 1.8 % at a/3 plus slack)
RIM_OPEN_WARN = 0.05      # share of the rim joined round the edge above this: a warning
VOLUME_WARN = 0.005       # |V_mesh / V_CAD - 1| above this: a warning (compliance = volume)
AREA_EQUAL = 1e-12        # A_front = A_rear (the same facets, duplicated)
KINDS = ("labels", "orient", "wall", "faces")


class Cut(NamedTuple):
    """One cap of a component. kind: "labels" (a two-sided diaphragm between a front and a rear region), "orient" (a
    two-sided diaphragm inside one region), "wall" (a cap with role "cap": split, no terminal; labelled by
    front_regions when given, else by the normal), "faces" (a 3D-modelled diaphragm: face terminals, no split).
    centre (m) and normal: a point of the cap and its front normal (from the cap into the front air)."""
    name: str
    kind: str
    front_regions: tuple = ()
    centre: tuple | None = None
    normal: tuple | None = None


def terminal_names(cuts: dict) -> list[str]:
    """The facet groups split_diaphragms makes: "<name>:front", "<name>:rear" per labels / orient cut."""
    return [f"{n}:{s}" for n, c in cuts.items() if c.kind in ("labels", "orient") for s in ("front", "rear")]


# ---- geometry helpers ------------------------------------------------------------------------------------------
def _facet_geometry(p, tri):
    """(centroids (n, 3), unit normals (n, 3), areas (n,)) of triangles tri (n, 3) of points p (3, N)."""
    X = p[:, tri]                                         # (3, n, 3)
    a, b, c = X[:, :, 0].T, X[:, :, 1].T, X[:, :, 2].T
    n = np.cross(b - a, c - a)
    ar = 0.5 * np.linalg.norm(n, axis=1)
    return (a + b + c) / 3, n / np.maximum(2 * ar, 1e-300)[:, None], ar


def facet_areas(mesh, fac) -> np.ndarray:
    """Areas of the straight triangles through the facets' vertices (the topology checks)."""
    fac = np.asarray(fac, int)
    if not len(fac):
        return np.zeros(0)
    return _facet_geometry(mesh.p, mesh.facets[:, fac].T)[2]


def geometric_areas(mesh, fac) -> np.ndarray:
    """Areas of the facets as meshed: facet_areas for a straight mesh, the curved triangles of a curved one (the
    area against the CAD)."""
    fac = np.asarray(fac, int)
    if not len(fac) or not is_curved(mesh):
        return facet_areas(mesh, fac)
    from skfem import ElementTetP1, FacetBasis
    fb = FacetBasis(mesh, ElementTetP1(), facets=fac, intorder=4, mapping=facet_mapping(mesh))
    return np.asarray(fb.dx.sum(axis=1), float)


def _tet_faces(t, tets, facet_nodes):
    """Local face of each (tet, facet): the index (0..3) of the tet's vertex not on the facet."""
    T = t[:, tets].T                                      # (n, 4)
    on = (T[:, :, None] == facet_nodes[:, None, :]).any(2)
    if not np.all(on.sum(1) == 3):
        raise RuntimeError("a mesh facet is not on its element")
    return np.argmin(on, axis=1)


def _faces_of(t, tets, local):
    """Sorted node triples of the local faces (tet, j): the tet's vertices except the j-th."""
    T = t[:, tets].T
    keep = np.ones(T.shape, bool)
    keep[np.arange(len(tets)), local] = False
    return np.sort(T[keep].reshape(-1, 3), axis=1)


class FacetIndex:
    """Facet index of sorted node triples, vectorised: the facets of a mesh encoded once as int64 keys
    (a N^2 + b N + c, a < b < c) and sorted; find() answers a whole (n, 3) array of triples by searchsorted. Built
    once per mesh (split_diaphragms rebuilds many groups on the same mesh: a dict per group cost minutes on 1M
    tetrahedra)."""

    def __init__(self, mesh):
        self.N = int(mesh.nvertices)
        F = np.sort(mesh.facets, axis=0).T
        self.table = None
        if float(self.N) ** 3 >= 2.0 ** 62:                # beyond int64 keys (1.6 M nodes): a dict, slower
            self.table = {tuple(c): i for i, c in enumerate(F.tolist())}
            return
        key = self._keys(F)
        self.order = np.argsort(key, kind="stable")
        self.sorted = key[self.order]

    def _keys(self, tri):
        tri = np.asarray(tri, np.int64).reshape(-1, 3)
        return (tri[:, 0] * self.N + tri[:, 1]) * self.N + tri[:, 2]

    def find(self, tri) -> np.ndarray:
        """Facet index of each sorted triple (n, 3); -1 where the mesh has no such facet."""
        tri = np.asarray(tri, np.int64).reshape(-1, 3)
        if self.table is not None:
            return np.array([self.table.get(tuple(x), -1) for x in tri.tolist()], int)
        if not len(tri) or not len(self.sorted):
            return -np.ones(len(tri), int)
        k = self._keys(tri)
        i = np.clip(np.searchsorted(self.sorted, k), 0, len(self.sorted) - 1)
        hit = (self.sorted[i] == k) & (tri.min(axis=1) >= 0) & (tri.max(axis=1) < self.N)
        return np.where(hit, self.order[i], -1)


def _rebuild(old_t, new_t, index, pairs):
    """New facet indices of (tet, local face) pairs: (tets, local) on the old numbering -> faces of the new
    connectivity new_t (same tet indices; tets missing in new_t are given by -1 and dropped). index: FacetIndex of
    the new mesh. Returns (facets, number not found)."""
    tets, local = pairs
    ok = tets >= 0
    tri = _faces_of(new_t, tets[ok], local[ok])
    out = index.find(tri)
    return out[out >= 0].astype(int), int((out < 0).sum())


def _pairs(mesh, fac, which=0):
    """(tets, local faces) of facets fac, on their first (which=0) adjacent tet."""
    fac = np.asarray(fac, int)
    tets = mesh.f2t[which, fac]
    return tets, _tet_faces(mesh.t, tets, mesh.facets[:, fac].T)


# ---- the split -------------------------------------------------------------------------------------------------
def _side(md, name, cut, kept, lab):
    """front flag of the first adjacent tet of each kept facet (the second tet is then the rear one), and the count
    of facets labelled by plane where labels were asked for."""
    m = md.mesh
    t0, t1 = m.f2t[0, kept], m.f2t[1, kept]
    fallback = 0
    if cut.kind == "labels" or (cut.kind == "wall" and cut.front_regions):
        fr = set(cut.front_regions)
        a = np.array([x in fr for x in lab[t0]])
        b = np.array([x in fr for x in lab[t1]])
        good = a != b
        if good.all() or cut.normal is None:
            if not good.all():
                raise ValueError(f"{name}: {int((~good).sum())} of {len(kept)} facets are not between a front and a "
                                 f"rear space")
            return a, 0
        fallback = int((~good).sum())
        front = a.copy()
        idx = np.nonzero(~good)[0]
        front[idx] = _plane_side(m, kept[idx], cut)
        return front, fallback
    if cut.normal is None:
        raise ValueError(f"{name}: no front normal to tell its two sides apart")
    return _plane_side(m, kept, cut), 0


def _oriented(tri, nf, ar, front):
    """Facet normals oriented consistently over the cut surface (neighbours across an edge traverse it in opposite
    directions), each connected piece signed by its area-weighted front normal: a facet at right angles to the cap's
    normal (the step of a stepped cap, the rim of a dish) gets the side its neighbours give it, not a guess. Edges
    with more than two facets (caps meeting) do not propagate; such facets keep their own sign."""
    n = len(tri)
    edges = {}
    for i, (a, b, c) in enumerate(tri.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            edges.setdefault((min(u, v), max(u, v)), []).append((i, (u, v)))
    flip = np.zeros(n, bool)
    done = np.zeros(n, bool)
    piece = -np.ones(n, int)
    np_ = 0
    for s in range(n):
        if done[s]:
            continue
        done[s], piece[s] = True, np_
        stack = [s]
        while stack:
            i = stack.pop()
            a, b, c = tri[i]
            for u, v in ((a, b), (b, c), (c, a)):
                if flip[i]:
                    u, v = v, u
                lst = edges[(min(u, v), max(u, v))]
                if len(lst) != 2:
                    continue
                j, (x, y) = lst[0] if lst[1][0] == i else lst[1]
                if done[j]:
                    continue
                flip[j] = (x, y) == (u, v)                # the same direction: j is the other way round
                done[j], piece[j] = True, np_
                stack.append(j)
        np_ += 1
    no = np.where(flip[:, None], -nf, nf)
    d = no @ front
    for k in range(np_):
        sel = piece == k
        if (ar[sel] * d[sel]).sum() < 0:
            no[sel] = -no[sel]
    return no


def _plane_side(m, kept, cut):
    """front flag of the first adjacent tet per facet: its own plane, oriented over the cut surface and signed by
    the cap's front normal (front_sign)."""
    tri = m.facets[:, kept].T
    xf, nf, ar = _facet_geometry(m.p, tri)
    no = _oriented(tri, nf, ar, np.asarray(cut.normal, float))
    cent = m.p[:, m.t[:, m.f2t[0, kept]]].mean(1).T       # (n, 3): the first tet's centroid
    return ((cent - xf) * no).sum(1) > 0


def split_diaphragms(md: MeshData, cuts: dict, wall_share_max: float = WALL_SHARE_MAX) -> MeshData:
    """md with the nodes on each cut duplicated (see the module docstring). cuts {name: Cut}; md.facets[name] holds the
    cut's facets. Returns a new MeshData: groups "<name>:front" / "<name>:rear" for labels and orient cuts, none for
    wall cuts, every other group remapped; stats["split"][name] = dict(facets, wall_share, area_front, area_rear,
    rim_nodes, rim_open, copies, joined_facets, plane_labelled). Raises ValueError with the reason when a cut cannot
    be split (no facets, more than wall_share_max of its area on a wall, sides not found)."""
    m = md.mesh
    if m.dim() != 3:
        raise ValueError("the diaphragm split needs a 3D mesh")
    p, t, F = vertices(m), m.t, m.facets
    nt = t.shape[1]
    lab = np.empty(nt, object)
    for r, el in md.elements.items():
        lab[np.asarray(el, int)] = r
    cutface = {}                                          # sorted node triple -> (cut, front tet, rear tet)
    info, side_pairs = {}, {}
    for name, cut in cuts.items():
        if cut.kind not in KINDS:
            raise ValueError(f"{name}: unknown cut kind {cut.kind!r}")
        if cut.kind == "faces":
            continue
        fac = np.asarray(md.facets.get(name, []), int)
        if not len(fac):
            raise ValueError(f"{name}: no mesh facets on the cut")
        ar = facet_areas(m, fac)
        two = m.f2t[1, fac] >= 0
        share = float(ar[~two].sum() / ar.sum())
        if share > wall_share_max:
            raise ValueError(f"{share * 100:.0f} % of {name} lies on a wall, limit {wall_share_max * 100:.0f} %. The "
                             "diaphragm cannot move there")
        kept = fac[two]
        front0, by_plane = _side(md, name, cut, kept, lab)
        t0, t1 = m.f2t[0, kept], m.f2t[1, kept]
        ft, rt = np.where(front0, t0, t1), np.where(front0, t1, t0)
        nodes = np.sort(F[:, kept], axis=0).T
        for k, (a, b) in zip(map(tuple, nodes.tolist()), zip(ft.tolist(), rt.tolist())):
            if k in cutface:
                raise ValueError(f"{name}: facets shared with {cutface[k][0]}")
            cutface[k] = (name, a, b)
        side_pairs[name] = (kept, ft, rt)
        # rim: nodes on edges used once by the cut's kept facets
        E = np.sort(np.vstack([nodes[:, [0, 1]], nodes[:, [1, 2]], nodes[:, [0, 2]]]), axis=1)
        ue, cnt = np.unique(E, axis=0, return_counts=True)
        rim = set(np.unique(ue[cnt == 1]).tolist())
        info[name] = dict(kind=cut.kind, facets=int(len(kept)), wall_facets=int((~two).sum()), wall_share=share,
                          area_cut=float(ar.sum()), rim_nodes=len(rim), rim=rim, tips=set(), copies=0,
                          inner_joined=0, plane_labelled=by_plane)
    if not cutface:
        return MeshData(md.mesh, md.elements, dict(md.facets), dict(md.stats, split={}))
    # node -> tets
    flat = t.ravel(order="F")                             # t[:, e] -> positions 4 e .. 4 e + 3
    order = np.argsort(flat, kind="stable")
    starts = np.searchsorted(flat[order], np.arange(p.shape[1] + 1))
    cut_nodes = np.unique(np.array(list(cutface.keys())).ravel())
    new_t = t.copy()
    extra = []                                            # old node index of each copy, in order
    npts = p.shape[1]
    for v in cut_nodes.tolist():
        star = order[starts[v]:starts[v + 1]] // 4
        parent = {e: e for e in star.tolist()}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        seen = {}
        touches = {e: [] for e in parent}                 # tet -> [(cut, "front" / "rear")]
        for e in star.tolist():
            others = [x for x in t[:, e].tolist() if x != v]
            for j in range(3):                            # the three faces through v
                key = tuple(sorted([v] + others[:j] + others[j + 1:]))
                c = cutface.get(key)
                if c is not None:
                    touches[e].append((c[0], "front" if e == c[1] else "rear"))
                    continue
                if key in seen:
                    parent[find(e)] = find(seen[key])
                else:
                    seen[key] = e
        fans = {}
        for e in parent:
            fans.setdefault(find(e), []).append(e)
        labelled = []
        for root, es in fans.items():
            lb = {x for e in es for x in touches[e]}
            if lb:
                labelled.append((es, lb))
        for es, lb in labelled:                           # a fan touching both sides of a cut keeps them joined at v:
            for cname in {c for c, _ in lb}:              # a crack tip on the rim (air passes round the edge), a leak
                if len({s for c, s in lb if c == cname}) == 2:   # inside it (check_split refuses); with two or more
                    if v in info[cname]["rim"]:           # fans as well (several cuts at one node)
                        info[cname]["tips"].add(v)
                    else:
                        info[cname]["inner_joined"] += 1
        if len(labelled) <= 1:                            # one fan: nothing to separate
            continue
        # the fan that keeps the node: rear only (most rear labels), every other labelled fan gets a copy
        keep = max(range(len(labelled)), key=lambda i: (all(s == "rear" for _, s in labelled[i][1]),
                                                        sum(s == "rear" for _, s in labelled[i][1])))
        for i, (es, lb) in enumerate(labelled):
            if i == keep:
                continue
            nid = npts + len(extra)
            extra.append(v)
            for e in es:
                col = new_t[:, e]
                col[col == v] = nid
            for cname in {c for c, _ in lb}:
                info[cname]["copies"] += 1
    P = np.hstack([p, p[:, extra]]) if extra else p
    mesh = curve_like(MeshTet(P, new_t.copy()), m, np.arange(nt))
    index = FacetIndex(mesh)
    # facet groups from (tet, local face) pairs
    facets = {}
    for name, fac in md.facets.items():
        c = cuts.get(name)
        if c is not None and c.kind != "faces":
            continue
        fac = np.asarray(fac, int)
        if not len(fac):
            facets[name] = fac
            continue
        facets[name], _ = _rebuild(t, new_t, index, _pairs(m, fac))
    bnd = set(mesh.boundary_facets().tolist())
    for name, (kept, ft, rt) in side_pairs.items():
        nodes = F[:, kept].T
        groups = {}
        for s, tets in (("front", ft), ("rear", rt)):
            groups[s], _ = _rebuild(t, new_t, index, (tets, _tet_faces(t, tets, nodes)))
        joined = int(sum(f not in bnd for f in groups["front"]))
        st = info[name]
        st.update(area_front=float(facet_areas(mesh, groups["front"]).sum()),
                  area_rear=float(facet_areas(mesh, groups["rear"]).sum()), joined_facets=joined,
                  area_mesh=float(geometric_areas(mesh, groups["front"]).sum()),
                  rim_open=len(st["tips"]) / max(st["rim_nodes"], 1))
        if cuts[name].kind in ("labels", "orient"):
            facets[f"{name}:front"], facets[f"{name}:rear"] = groups["front"], groups["rear"]
    for st in info.values():
        st.pop("rim")
        st["tips"] = len(st["tips"])
    return MeshData(mesh, md.elements, facets, dict(md.stats, split=info, n_nodes=mesh.nvertices))


# ---- clean-up and checks ---------------------------------------------------------------------------------------
def tet_volumes(mesh) -> np.ndarray:
    """Volume of each tetrahedron (of the curved one for a curved mesh)."""
    if is_curved(mesh):
        from skfem import Basis, ElementTetP1
        return np.asarray(Basis(mesh, ElementTetP1(), intorder=3).dx.sum(axis=1), float)
    X = mesh.p[:, mesh.t]                                 # (3, 4, n)
    a, b, c = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]
    return np.abs(np.einsum("in,in->n", a, np.cross(b.T, c.T).T)) / 6


def components(mesh) -> np.ndarray:
    """Component label per tetrahedron (joined through shared faces)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    f2t = mesh.f2t
    inner = f2t[1] >= 0
    n = mesh.t.shape[1]
    g = coo_matrix((np.ones(int(inner.sum())), (f2t[0, inner], f2t[1, inner])), shape=(n, n))
    return connected_components(g, directed=False)[1]


def drop_isolated(md: MeshData, terminals) -> tuple[MeshData, list[float]]:
    """Keep only the mesh pieces (joined through faces) that hold a facet of a terminal; (MeshData, [volume m^3 of
    each piece dropped]). Element and facet groups are remapped; nodes are compacted."""
    m = md.mesh
    comp = components(m)
    held = set()
    for tname in terminals:
        fac = np.asarray(md.facets.get(tname, []), int)
        if len(fac):
            held |= set(comp[m.f2t[0, fac]].tolist())
    if not held:                                          # (else every piece would be dropped: an empty mesh)
        raise ValueError(f"no mesh facets on {', '.join(map(str, terminals))}" if len(terminals)
                         else "no driver or opening, nothing to keep")
    keep = np.isin(comp, sorted(held))
    if keep.all():
        return md, []
    vol = tet_volumes(m)
    dropped = sorted((float(vol[comp == c].sum()) for c in np.unique(comp[~keep])), reverse=True)
    old = np.nonzero(keep)[0]
    tmap = -np.ones(m.t.shape[1], int)
    tmap[old] = np.arange(len(old))
    T = m.t[:, old]
    used = np.unique(T)
    nmap = -np.ones(m.p.shape[1], int)
    nmap[used] = np.arange(len(used))
    mesh = curve_like(MeshTet(vertices(m)[:, used], nmap[T]), m, old)
    index = FacetIndex(mesh)
    facets = {}
    for name, fac in md.facets.items():
        fac = np.asarray(fac, int)
        if not len(fac):
            facets[name] = fac
            continue
        tets, local = _pairs(m, fac)
        ok = keep[tets]
        tri = _faces_of(m.t, tets[ok], local[ok])
        found = index.find(np.sort(nmap[tri], axis=1))
        facets[name] = found[found >= 0].astype(int)
    elements = {r: tmap[np.asarray(el, int)][tmap[np.asarray(el, int)] >= 0] for r, el in md.elements.items()}
    return MeshData(mesh, elements, facets, dict(md.stats, dropped=dropped, n_nodes=mesh.nvertices,
                                                 n_elements=mesh.nelements)), dropped


def check_split(md: MeshData, cuts: dict, areas_cad: dict | None = None, volume_cad: float | None = None) -> list[str]:
    """The mesh and terminal checks of a split mesh (design 5.1). Raises ValueError naming the reason for a refusal
    (front and rear areas differ: the lips are not the same facets; a cut left joined inside its rim; no terminal
    facets); returns warnings: area against the CAD area beyond 3 %, cut facets on a wall, rim joined round the edge
    beyond 5 %, mesh volume against the CAD volume beyond 0.5 % (the dropped pieces listed)."""
    out = []
    sp = md.stats.get("split", {})
    for name, cut in cuts.items():
        if cut.kind == "faces":
            continue
        st = sp.get(name)
        if st is None:
            raise ValueError(f"{name}: not split")
        if st["inner_joined"]:
            raise ValueError(f"{name}: {st['inner_joined']} nodes inside the cut stayed joined. The two sides leak")
        if cut.kind in ("labels", "orient"):
            af, ar = st["area_front"], st["area_rear"]
            if not af or abs(af - ar) > AREA_EQUAL * max(af, ar):
                raise ValueError(f"{name}: front area {af * 1e4:.3f} cm², rear {ar * 1e4:.3f} cm². The two sides are "
                                 f"not the same facets")
            if areas_cad and areas_cad.get(name):
                a0 = float(areas_cad[name])
                af = st.get("area_mesh", af)              # (a curved mesh: its curved facets)
                if abs(af / a0 - 1) > AREA_CAD_WARN:
                    out.append(f"{name} mesh area {af * 1e4:.1f} cm² against {a0 * 1e4:.1f} cm² in the CAD, "
                               f"{(af / a0 - 1) * 100:+.1f} %")
        if st["wall_facets"]:
            out.append(f"{st['wall_share'] * 100:.1f} % of {name} lies on a wall and is left out")
        if st["rim_open"] > RIM_OPEN_WARN:
            out.append(f"{name} has its rim open over {st['rim_open'] * 100:.0f} %. Air passes round its edge")
        if st.get("joined_facets"):
            out.append(f"{name} has {st['joined_facets']} mesh facets joined at the rim")
    if volume_cad:
        v = float(tet_volumes(md.mesh).sum())
        if abs(v / volume_cad - 1) > VOLUME_WARN:
            dr = md.stats.get("dropped", [])
            extra = f". {len(dr)} sealed pieces of {sum(dr) * 1e6:.0f} cm³ left out" if dr else ""
            out.append(f"Mesh volume {v * 1e3:.3f} L against {volume_cad * 1e3:.3f} L in the CAD, "
                       f"{(v / volume_cad - 1) * 100:+.2f} %{extra}")
    return out
