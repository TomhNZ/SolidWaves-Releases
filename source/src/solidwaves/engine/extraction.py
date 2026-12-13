"""Laplace (potential-flow) extraction of the 1D model of a duct, line or horn between two caps.

    div grad phi = 0 in the air between the caps,  phi = 0 on cap A,  phi = 1 on cap B,  d phi/dn = 0 on walls

    Q        = integral |grad phi|^2 dV        flux for a unit potential difference
    L_eff    = S_A / Q                         acoustic (inertance) length referred to cap A's area
    S(phi)   = iso-surface area                low-frequency wavefront area (marching tets / triangles)
    x(phi)   = (1/Q) integral_0^phi S dphi'    path coordinate; makes rho int dx/S = rho/Q exactly
    V_1D/V   = (integral S^2 dphi / Q) / V     how much volume a 1D model built this way carries
    branches = connected pieces of each iso-surface (Reeb-graph check; 1 everywhere = single path)

On a 2D section with constant depth H (2.5D) every area is the iso-line length times H. A body inside the space that
is no extrusion (a motor proxy, StepModel.inner_bodies) takes its depth out of the section: each triangle carries its
air's share of H (MeshData.stats["thickness"], tier1._section_mesh), and the flow, the volumes and the areas are
weighted by it, the depth-averaged flow of the section.

A line closed at one end with no end wall (a wedge tip, a dead end of any shape) has only one cap. Its closed-line
extraction first solves the low-frequency flow of a closed pipe - uniform compression everywhere, the only exit
at the open cap -

    div grad u = -1 in the air,  u = 0 on the open cap,  du/dn = 0 on all walls (the closed end included)

whose maximum marks the dead end (t = sqrt(1 - u / u_max) is 0 there; t = x / L in a uniform pipe). The air with
t <= 0.02 (a level about 2 % in, across the whole section) then takes phi = 0, and the line is the Laplace
extraction above from there to the open cap; the air behind that level adds its length x0 = V0 / S(t0) at
the start (its volume is in the first segment). No end surface is needed, and none sizes the mesh.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pyamg
import scipy.sparse as sp
import scipy.sparse.csgraph as csg
from skfem import (Basis, BilinearForm, ElementTetP1, ElementTetP2, ElementTriP1, ElementTriP2, FacetBasis, asm,
                   condense)
from skfem.helpers import dot, grad

from .duct import AreaProfile
from .meshing import MeshData


@dataclass
class LaplaceResult:
    dim: int
    depth: float
    Q: float
    V: float
    area_a: float
    area_b: float
    levels: np.ndarray
    S: np.ndarray
    x: np.ndarray
    mean_path: float
    V1D: float
    branches: list
    n_dofs: int
    iterations: int
    residual: float
    mesh: object
    phi: np.ndarray            # vertex values
    closed: bool = False       # closed-line extraction (one cap): phi = 0 on the dead end found by the flow
    axis: int = 2              # 2.5D: the axis normal to the section (the in-plane coordinates are the other two)
    x0: float = 0.0            # closed line: length of the dead end behind the phi = 0 level (added to the start)
    thickness: np.ndarray | None = None   # 2.5D: each triangle's share of the depth (a body inside), None: all of it

    @property
    def L_eff(self) -> float:
        return self.area_a / self.Q


# progress inside a job: set by the job runner (extract_jobs) to a callable(text); None = silent
PHASE = None


def phase(text: str) -> None:
    if PHASE is not None:
        PHASE(text)


DIRECT_MAX_3D = 250_000              # 3D systems up to this size fall back to a direct solve; larger ones fail clearly
SA_SMOOTH = ("jacobi", {"weighting": "local"})   # block L: the prolongation smoothed with a local weight; the default
#                                      ("diagonal") estimates each level's spectral radius first: TH7's 211,000 mesh
#                                      points 4.3 s against 0.9 s set-up, 49 against 53 cycles, the same flow within
#                                      the tolerance
PLAIN_FIRST = 300                    # block L: smoothed-aggregation cycles of a "plain" solve before plain aggregation
#                                      (BANDPASS4's entry flow 193 at 1e-8)
_AMG: dict = {}                      # block L: the last multigrid set-up, by its matrix (amg_for)


def amg_for(A, plain: bool = False):
    """The multigrid solver of A: the one set up last when A is the same matrix (a line's flow, then the near-field
    solves of its driver faces on the same mesh: one set-up for all), else a new one. plain: plain aggregation."""
    A = A.tocsr()
    key = (bool(plain), A.shape, A.nnz)
    hit = _AMG.get("key") == key and _same_matrix(_AMG["A"], A)
    if not hit:
        _AMG.clear()
        smooth = None if plain else SA_SMOOTH
        _AMG.update(key=key, A=A, ml=pyamg.smoothed_aggregation_solver(A, symmetry="symmetric", smooth=smooth))
    _AMG["uses"] = _AMG.get("uses", 0) + 1
    return _AMG["ml"]


def amg_cg(ml, b, tol: float, maxiter: int, residuals=None):
    """CG with one multigrid V-cycle as its preconditioner: ml.solve(b, accel="cg") without its preconditioner's two
    residual products and norms per cycle (pyamg's aspreconditioner runs solve(maxiter=1), which forms b - A x before
    and after the cycle). The iterates are the same; a cycle costs about 40 % less on a line's mesh."""
    from pyamg.krylov import cg
    from scipy.sparse.linalg import LinearOperator
    A = ml.levels[0].A
    cycle = getattr(ml, "_MultilevelSolver__solve", None)
    if cycle is None or len(ml.levels) == 1:
        M = ml.aspreconditioner()
    else:
        def vcycle(r):
            r = np.ravel(r)
            x = np.zeros_like(r)
            cycle(0, x, r, "V", 1)
            return x
        M = LinearOperator(A.shape, vcycle, dtype=A.dtype)
    return cg(A, b, tol=tol, maxiter=maxiter, M=M, residuals=residuals)[0]


DIRECT_ENV = "SOLIDWAVES_T1_SOLVER"   # "multigrid": Tier 1's static solves by multigrid only (a comparison)
DIRECT_MIN = 20_000                  # PARDISO for a static solve from this many mesh points (smaller: multigrid's
#                                      set-up is as quick)
DIRECT_ONE_THREADS = 4               # a matrix with one right-hand side (a line's flow, an entry flow) on PARDISO from
#                                      this many threads: BANDPASS4's entry flows 16.0 s against multigrid's 15.5 s on 2
#                                      threads; PARDISO's factorisation 5.5, 3.2, 2.4 s on 1, 2, 3 threads (166,000
#                                      points), multigrid one thread
_LU: dict = {}                       # V4: the last PARDISO factor, by its matrix (direct_for)


def direct_for(A):
    """PARDISO's factor of the symmetric positive definite A, kept for every right-hand side of the same matrix (a
    line's flow and its driver faces, a chamber's faces), or None: PARDISO not loaded, A small (DIRECT_MIN), its
    memory above the run's budget (compute.memory_budget) or the factorisation failed. Multigrid then."""
    if os.environ.get(DIRECT_ENV, "").strip().lower() == "multigrid" or A.shape[0] < DIRECT_MIN:
        return None
    from .sparse_solve import pardiso, set_threads
    m = pardiso()
    if m is None:
        return None
    A = A.tocsr()
    key = A.shape + (A.nnz,)
    if _LU.get("key") == key and _same_matrix(_LU["A"], A):
        return _LU["s"]
    _LU.clear()
    try:
        set_threads()
        s = m.MKLPardisoSolver(A, matrix_type=2, factor=False)
        from .compute import memory_budget
        ip = s.iparm
        if max(ip[14], ip[15] + ip[16]) * 1024 > memory_budget():
            return None
        s.refactor(A)
    except Exception:                                    # noqa: BLE001 - not positive definite, memory: multigrid
        return None
    _LU.update(key=key, A=A, s=s)
    return s


def _direct_one() -> bool:
    """A single solve goes to PARDISO: PARDISO has DIRECT_ONE_THREADS threads or more here."""
    from .sparse_solve import threads_wanted
    return threads_wanted() >= DIRECT_ONE_THREADS


def spd_solve(A, b, tol: float, maxiter: int, plain: bool = False, rhs: int = 1):
    """x of the symmetric positive definite A x = b: PARDISO's factor of A shared by all its rhs right-hand sides
    (direct_for) when there are several or PARDISO has DIRECT_ONE_THREADS threads, else multigrid CG to tol. V4
    (1.12): BANDPASS4's chamber masses 13.1 against 7.1 s, PORTED4's one driver face 1.1 s multigrid, 1.4 s PARDISO."""
    s = direct_for(A) if rhs > 1 or _direct_one() else None
    if s is not None:
        x = s.solve(np.asarray(b, float))
        if np.all(np.isfinite(x)):
            return x
    return amg_cg(amg_for(A, plain=plain), b, tol, maxiter)


def _same_matrix(A, B) -> bool:
    if A is B:
        return True
    A.sum_duplicates()
    B.sum_duplicates()
    A.sort_indices()
    B.sort_indices()
    return (np.array_equal(A.indptr, B.indptr) and np.array_equal(A.indices, B.indices)
            and np.array_equal(A.data, B.data))


_K: dict = {}                        # block L: the last stiffness matrix, by its mesh and element (stiffness)


def stiffness(m, order: int, thick=None):
    """(basis, Laplace stiffness matrix) of a mesh: assembled once for the solves of one mesh (a line's flow and its
    near-field solves), by the mesh's points and elements. thick: each element's share of the section's depth
    (thickness), the flow weighted by it."""
    key = (type(m).__name__, m.p.shape, m.t.shape, int(order), None if thick is None else float(np.sum(thick)))
    hit = _K.get("key") == key and np.array_equal(_K["p"], m.p) and np.array_equal(_K["t"], m.t) and \
        (thick is None or np.array_equal(_K["w"], thick))
    if not hit:
        _K.clear()
        ib = Basis(m, _elements(m.dim(), order), intorder=2 if order == 1 else 4)
        if thick is None:
            A = asm(BilinearForm(lambda u, v, w: dot(grad(u), grad(v))), ib).tocsr()
        else:
            A = asm(BilinearForm(lambda u, v, w: w.k * dot(grad(u), grad(v))), ib, k=per_point(ib, thick)).tocsr()
        _K.update(key=key, p=m.p, t=m.t, w=None if thick is None else np.array(thick), v=(ib, A))
    return _K["v"]


def thickness(md) -> np.ndarray | None:
    """Each element's share of a 2.5D section's depth (a body inside the space), or None: the whole depth."""
    w = (getattr(md, "stats", None) or {}).get("thickness")
    return None if w is None else np.asarray(w, float)


def per_point(ib, thick) -> np.ndarray:
    """An element field at a basis' quadrature points, (elements, points)."""
    return np.repeat(np.asarray(thick, float)[:, None], ib.dx.shape[1], axis=1)


def weighted_dx(ib, thick) -> np.ndarray:
    """The basis' quadrature weights, times each element's thickness when there is one."""
    return ib.dx if thick is None else ib.dx * per_point(ib, thick)


def facet_measure(m, facets, thick=None) -> float:
    """The length (area) of a facet group; on a section with a thickness, each facet times its element's."""
    dx = FacetBasis(m, _elements(m.dim(), 1), facets=facets).dx
    if thick is None:
        return float(dx.sum())
    return float((dx * np.asarray(thick, float)[m.f2t[0][facets]][:, None]).sum())


def release() -> None:
    """The kept stiffness matrix, multigrid set-up and PARDISO factor dropped (at the end of a job: their memory)."""
    _AMG.clear()
    _LU.clear()
    _K.clear()


def solve_spd(A, b, dim: int, tol: float = 1e-10, maxiter: int = 400, what: str = "potential", plain: bool = False):
    """Solve the symmetric positive definite system A x = b of a potential problem; returns (x, iterations,
    relative residual). A 2D section (2.5D) is solved directly (sparse LU: a second or two even on fine meshes;
    multigrid on 2D P2 meshes with long Neumann walls can stall for minutes). 3D: smoothed-aggregation multigrid
    with CG, at most `maxiter` cycles; if that does not converge, a direct solve when the system is small enough,
    else a clear error (no silent hour-long iteration). plain: plain aggregation first, smoothed aggregation if it
    does not converge. The entry correction's flow (a chamber with a uniform source, a small fixed end far off)
    stalls with smoothed aggregation: FINAL fine, 159,000 mesh points, 401 cycles in 19-22 s to a residual of
    2e-7; plain aggregation converges to 1e-10 in 160 cycles, 7-8 s, the same solution within 1e-10. A line's flow
    is the other way round: 6x6.5 fine, 681,000 points, smoothed 36 cycles 21 s, plain 69 cycles 35 s. Block L: with
    the local weight (SA_SMOOTH) smoothed aggregation takes the entry flow too (PORTED2's 157,000 points: 51 cycles
    against plain's 93, the same solution within 1e-13), at most PLAIN_FIRST cycles before plain aggregation."""
    import scipy.sparse.linalg as spl
    n = A.shape[0]
    if dim == 3 and _direct_one() and direct_for(A) is not None:   # V4: PARDISO from DIRECT_ONE_THREADS
        phase(f"solving the {what}, {n:,} mesh points")
        x = direct_for(A).solve(np.asarray(b, float))
        rr = float(np.linalg.norm(b - A @ x) / max(np.linalg.norm(b), 1e-300))
        if np.all(np.isfinite(x)) and rr <= max(tol * 10, 1e-9):
            return x, 0, rr
    if plain and dim == 3:
        phase(f"solving the {what}, {n:,} mesh points")
        for flat, cap in ((False, min(maxiter, PLAIN_FIRST)), (True, maxiter)) if SA_SMOOTH is not None else \
                ((True, maxiter),):
            res = []
            x = amg_cg(amg_for(A, plain=flat), b, tol, cap, res)
            rr = float(np.linalg.norm(b - A @ x) / max(np.linalg.norm(b), 1e-300))
            if np.isfinite(rr) and rr <= tol * 10:
                return x, len(res), rr
    if dim == 2:
        phase(f"solving the {what}, {n:,} mesh points")
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", spl.MatrixRankWarning)
            x = spl.spsolve(A.tocsc(), b)
        rr = float(np.linalg.norm(b - A @ x) / max(np.linalg.norm(b), 1e-300))
        if np.all(np.isfinite(x)) and np.isfinite(rr) and rr <= 1e-6:
            return x, 0, rr
        # singular: a piece of air without a fixed potential (cut off by a diaphragm on the section); multigrid
        # with CG still gives the solution where it is defined
        phase(f"solving the {what} again, {n:,} mesh points")
        res = []
        x = pyamg.smoothed_aggregation_solver(A, symmetry="symmetric").solve(b, tol=tol, accel="cg", maxiter=800,
                                                                             residuals=res)
        rr = float(np.linalg.norm(b - A @ x) / max(np.linalg.norm(b), 1e-300))
        return x, len(res), rr
    phase(f"solving the {what}, {n:,} mesh points")
    res = []
    x = amg_cg(amg_for(A), b, tol, maxiter, res)
    rr = float(np.linalg.norm(b - A @ x) / max(np.linalg.norm(b), 1e-300))
    if np.isfinite(rr) and rr <= 1e-6:
        return x, len(res), rr
    if SA_SMOOTH is not None:                            # the default smoothing before a direct solve
        res = []
        x = pyamg.smoothed_aggregation_solver(A, symmetry="symmetric").solve(b, tol=tol, accel="cg", maxiter=maxiter,
                                                                             residuals=res)
        rr = float(np.linalg.norm(b - A @ x) / max(np.linalg.norm(b), 1e-300))
        if np.isfinite(rr) and rr <= 1e-6:
            return x, len(res), rr
    if n <= DIRECT_MAX_3D:
        phase(f"solving the {what} directly, {n:,} mesh points")
        x = spl.spsolve(A.tocsc(), b)
        rr = float(np.linalg.norm(b - A @ x) / max(np.linalg.norm(b), 1e-300))
        return x, len(res), rr
    raise RuntimeError(f"the {what} solve did not converge on {n:,} mesh points. Ignore the braces or close the "
                       "model off with interfaces.")


def _elements(dim, order):
    if dim == 2:
        return ElementTriP1() if order == 1 else ElementTriP2()
    return ElementTetP1() if order == 1 else ElementTetP2()


def solve_potential(md: MeshData, cap_a: str, cap_b: str, order: int = 1, tol: float = 1e-11):
    m = md.mesh
    ib, A = stiffness(m, order, thickness(md))
    for c in (cap_a, cap_b):
        if len(md.facets.get(c, [])) == 0:
            raise ValueError(f"the surface {c!r} is not part of this line's mesh"
                             + (" (it does not cross the 2.5D section plane)" if m.dim() == 2 else ""))
    D0 = ib.get_dofs(md.facets[cap_a]).all()
    D1 = ib.get_dofs(md.facets[cap_b]).all()
    x = np.zeros(ib.N)
    x[D1] = 1.0
    I = ib.complement_dofs(np.r_[D0, D1])
    Ai, bi = condense(A, np.zeros(ib.N), x=x, I=I)[:2]
    x[I], it, rr = solve_spd(Ai.tocsr(), bi, m.dim(), tol=min(tol * 10, 1e-10))
    return ib, x, it, rr, A


def crack(md: MeshData, walls: dict) -> MeshData:
    """Turn internal surfaces into walls: the nodes on each named facet group (walls: name -> (point, normal), SI)
    are duplicated for the elements on its +normal side, so the potential may jump across it (d phi/dn = 0 on
    both faces). Used for a driver whose diaphragm sits inside one air space (a tapped horn): without it the
    potential flow would pass through the cut-out."""
    m = md.mesh
    dim = m.dim()
    p, t, F = m.p, m.t.copy(), m.facets
    named = {k: [tuple(sorted(F[:, i])) for i in idx] for k, idx in md.facets.items() if k not in walls}
    pts = [p]
    n_nodes = p.shape[1]
    cent = p[:, t].mean(1)
    for name, (pt, nrm) in walls.items():
        if len(md.facets.get(name, [])) == 0:
            continue
        nodes = np.unique(F[:, md.facets[name]])
        keep = [i for i in range(3) if i != md.stats.get("plane", (2, 0))[0]] if dim == 2 else [0, 1, 2]
        q = np.asarray(pt, float)[keep]
        n = np.asarray(nrm, float)[keep]
        n = n / np.linalg.norm(n)
        plus = ((cent - q[:, None]) * n[:, None]).sum(0) > 0
        new = -np.ones(n_nodes + sum(x.shape[1] for x in pts[1:]), int)
        base = sum(x.shape[1] for x in pts)
        new[nodes] = base + np.arange(len(nodes))
        pts.append(p[:, nodes])
        sel = plus & np.isin(t, nodes).any(0)
        sub = t[:, sel]
        hit = np.isin(sub, nodes)
        sub[hit] = new[sub[hit]]
        t[:, sel] = sub
    mesh = type(m)(np.hstack(pts), t)
    lookup = {tuple(c): i for i, c in enumerate(np.sort(mesh.facets, axis=0).T)}
    facets = {k: np.array([lookup[x] for x in v if x in lookup], int) for k, v in named.items()}
    return MeshData(mesh, md.elements, facets, dict(md.stats, cracks=list(walls)))


def laplace_extraction(md: MeshData, cap_a: str, cap_b: str, order: int = 1, depth: float = 1.0,
                       n_levels: int = 400, n_branch_levels: int = 50, walls: dict | None = None) -> LaplaceResult:
    if walls:
        md = crack(md, walls)
    m = md.mesh
    dim = m.dim()
    H = depth if dim == 2 else 1.0
    w = thickness(md) if dim == 2 else None
    ib, x, it, rr, A = solve_potential(md, cap_a, cap_b, order)
    phase("area profile and branch check")
    Q = float(x @ (A @ x)) * H                           # the flow's energy (the quadrature of |grad phi|^2)
    V = float(weighted_dx(ib, w).sum()) * H
    area = lambda c: facet_measure(m, md.facets[c], w) * H   # noqa: E731
    pv = x[ib.nodal_dofs[0]] if order == 2 else x
    lv = np.linspace(0.002, 0.998, n_levels)
    S = iso_measures(m.p, m.t, pv, lv, w) * H
    xl = np.r_[0, np.cumsum(0.5 * (S[1:] + S[:-1]) * np.diff(lv))] / Q + lv[0] * S[0] / Q
    mean_path = xl[-1] + (1 - lv[-1]) * S[-1] / Q
    V1D = float((np.trapezoid(S ** 2, lv) + lv[0] * S[0] ** 2 + (1 - lv[-1]) * S[-1] ** 2) / Q)   # incl. end slices
    return LaplaceResult(dim, H, Q, V, area(cap_a), area(cap_b), lv, S, xl, float(mean_path), V1D,
                         branch_counts(m, pv, np.linspace(0.01, 0.99, n_branch_levels)), ib.N, it, rr, m, pv,
                         axis=md.stats.get("plane", (2, 0))[0], thickness=w)


T0_CLOSED = 0.02                     # a closed line's phi = 0 level: t = sqrt(1 - u / u_peak) <= T0_CLOSED
ZONE_NODES = 0.005                   # ... holding at least this share of the nodes per dead end
DEAD_END_SHARE = 0.8                 # dead ends whose closed-pipe peak is this share of the highest or more are pinned
DEAD_END_LEVELS = np.linspace(0.98, DEAD_END_SHARE, 13)


def dead_end_ratio(A, u, share: float = DEAD_END_SHARE) -> np.ndarray:
    """u over the peak of its own dead end, per node (A: the stiffness matrix, for the neighbours). A closed line
    with several dead ends (6x6.5's channel behind the baffles: two arms meeting at its opening, each split into a
    piece per driver row) has a peak of the closed-pipe flow in each; measured against the highest alone, a slightly
    shallower one never reaches the phi = 0 level, its air stands at the junction's phi and every driver in it is
    tapped there - which ones depended on the mesh. The dead ends are found level by level, from 0.98 down to
    `share` of u_max: a piece of the air above the level that holds no dead end found so far, with at least 1 % of the
    nodes, is a new one, measured against its own maximum (one piece at a flat end wall however noisy its top);
    everything else is measured against u_max. share > 1: the highest only."""
    um = max(float(u.max()), 1e-30)
    if share > 1:
        return u / um
    A = sp.csr_matrix(A).tocoo()
    ref = np.full(len(u), um)
    seen = np.zeros(len(u), bool)                    # nodes of the dead ends found so far
    small = max(0.01 * len(u), 8)
    for s in DEAD_END_LEVELS[DEAD_END_LEVELS >= share - 1e-9]:
        hi = u >= s * um
        keep = hi[A.row] & hi[A.col]
        G = sp.coo_matrix((np.ones(int(keep.sum())), (A.row[keep], A.col[keep])), shape=(len(u), len(u)))
        n, lab = csg.connected_components(G, directed=False)
        lab_hi = lab[hi]
        cnt = np.bincount(lab_hi, minlength=n)
        has = np.zeros(n, bool)
        has[lab[hi & seen]] = True
        new = (cnt >= small) & ~has
        if not new.any():
            continue
        top = np.zeros(n)
        np.maximum.at(top, lab_hi, u[hi])
        m = hi & new[lab]
        ref[m] = top[lab[m]]
        seen |= m
    r = u / np.maximum(ref, 1e-30)
    # each dead end's phi = 0 zone (t = sqrt(1 - r) <= T0_CLOSED, the last 2 % of a pipe: 2 % of its nodes) must
    # span its section: on a coarse mesh of a short, uneven arm it can be one node (that arm then stands at the
    # junction's phi). On a line with two or more dead ends, a zone with too few nodes is widened (t scaled down
    # there) until it holds ZONE_NODES of the nodes; a line with one dead end is left as it is.
    need = max(8, ZONE_NODES * len(u))
    groups = np.unique(ref[seen])
    if len(groups) < 2:                              # one dead end: as before (a narrow closed end keeps its zone)
        return r
    for rv in groups:
        g = seen & (ref == rv)
        tg = np.sqrt(np.clip(1 - r[g], 0, 1))
        if len(tg) < need:
            continue
        t_need = float(np.partition(tg, int(need) - 1)[int(need) - 1])
        if t_need > T0_CLOSED:
            k = max(T0_CLOSED / t_need, 0.15)
            r[g] = 1 - (k * tg) ** 2
    return r


def closed_extraction(md: MeshData, cap_b: str, order: int = 1, depth: float = 1.0, n_levels: int = 400,
                      n_branch_levels: int = 50, walls: dict | None = None, tol: float = 1e-11) -> LaplaceResult:
    """Closed-line extraction (see the module docstring): the line from its closed end (no surface) to cap_b."""
    from skfem import LinearForm
    if walls:
        md = crack(md, walls)
    m = md.mesh
    dim = m.dim()
    H = depth if dim == 2 else 1.0
    w = thickness(md) if dim == 2 else None
    if len(md.facets.get(cap_b, [])) == 0:
        raise ValueError(f"the surface {cap_b!r} is not part of this line's mesh"
                         + (" (it does not cross the 2.5D section plane)" if dim == 2 else ""))
    # 1. the closed-pipe flow, on linear elements (it only locates the dead end: a P2 solve of the same mesh costs
    # 8 times the unknowns for no change in the level used)
    ib1 = Basis(m, _elements(dim, 1), intorder=2)
    if w is None:
        A1 = asm(BilinearForm(lambda u, v, w_: dot(grad(u), grad(v))), ib1)
        rhs = asm(LinearForm(lambda v, w_: v), ib1)
    else:                                              # (a body's depth out of the section: compression and flow)
        A1 = asm(BilinearForm(lambda u, v, w_: w_.k * dot(grad(u), grad(v))), ib1, k=per_point(ib1, w))
        rhs = asm(LinearForm(lambda v, w_: w_.k * v), ib1, k=per_point(ib1, w))
    D1 = ib1.get_dofs(md.facets[cap_b]).all()
    # air not connected to the open cap (a sliver cut off by a diaphragm wall on a 2D section) has no flow out:
    # it is held at the open end's value so the problem stays well posed (it is a tiny part of the volume)
    f2t = m.f2t
    inner = f2t[1] >= 0
    G = sp.coo_matrix((np.ones(int(inner.sum())), (f2t[0][inner], f2t[1][inner])), shape=(m.nelements,) * 2)
    _, lab = csg.connected_components(G, directed=False)
    keep = np.isin(lab, np.unique(lab[f2t[0][md.facets[cap_b]]]))
    if not keep.all():
        D1 = np.unique(np.r_[D1, ib1.element_dofs[:, ~keep].ravel()])
    D1 = np.unique(np.r_[D1, np.nonzero(np.abs(A1.diagonal()) < 1e-300)[0]])   # nodes no element uses (a wall's copies)
    I1 = ib1.complement_dofs(D1)
    Ai, bi = condense(A1, rhs, D=D1)[:2]
    u = np.zeros(ib1.N)
    u[I1], _, rr = solve_spd(Ai.tocsr(), bi, dim, tol=max(tol, 1e-10), what="closed-pipe flow")
    # 2. the dead end: where the closed-pipe flow starts (t = sqrt(1 - u / u_max) small). From there the line is an
    # ordinary Laplace extraction, phi = 0 on that bit of air and phi = 1 on the open cap (exact inertance rho / Q)
    ru = dead_end_ratio(A1, u, DEAD_END_SHARE if not walls else 2.0)   # each dead end against its own peak (a
                                                       # line with a diaphragm inside: the highest only, as before)
    t = np.sqrt(np.clip(1 - ru, 0.0, 1.0))
    t0 = 0.02                                          # a level that spans the whole section, about 2 % in
    # the air behind it adds its length at the start: its volume over the section there (exact for a pipe; the
    # levels nearer the dead end do not span the section, so they are not used)
    tq = np.sqrt(np.clip(1 - ib1.interpolate(ru).value, 0.0, 1.0)).ravel()
    V0 = float((weighted_dx(ib1, w) * H).ravel()[tq <= t0].sum())
    x0 = V0 / max(float(iso_measure(m.p, m.t, t, t0, w)) * H, 1e-12)
    ib, A = stiffness(m, order, w)
    D = ib.get_dofs(md.facets[cap_b]).all()
    if not keep.all():
        D = np.unique(np.r_[D, ib.element_dofs[:, ~keep].ravel()])
    D = np.unique(np.r_[D, np.nonzero(np.abs(A.diagonal()) < 1e-300)[0]])
    if order == 2:                                     # t on the P2 nodes: vertices, and edge midpoints (mean)
        t2 = np.zeros(ib.N)
        t2[ib.nodal_dofs[0]] = t
        ed = m.edges if dim == 3 else m.facets
        t2[(ib.edge_dofs if dim == 3 else ib.facet_dofs)[0]] = 0.5 * (t[ed[0]] + t[ed[1]])
        t = t2
    D0 = np.nonzero(t <= t0)[0]
    x = np.zeros(ib.N)
    x[D] = 1.0
    I = ib.complement_dofs(np.r_[D0, D])
    Ai, bi = condense(A, np.zeros(ib.N), x=x, I=I)[:2]
    x[I], it, rr = solve_spd(Ai.tocsr(), bi, dim, tol=max(tol, 1e-10))
    phase("area profile and branch check")
    Q = float(x @ (A @ x)) * H                           # the flow's energy (the quadrature of |grad phi|^2)
    V = float(weighted_dx(ib, w).sum()) * H
    pv = x[ib.nodal_dofs[0]] if order == 2 else x
    lv = np.linspace(0.002, 0.998, n_levels)
    S = iso_measures(m.p, m.t, pv, lv, w) * H
    xl = np.r_[0, np.cumsum(0.5 * (S[1:] + S[:-1]) * np.diff(lv))] / Q + lv[0] * S[0] / Q
    mean_path = xl[-1] + (1 - lv[-1]) * S[-1] / Q
    V1D = float((np.trapezoid(S ** 2, lv) + lv[0] * S[0] ** 2 + (1 - lv[-1]) * S[-1] ** 2) / Q)
    area_b = facet_measure(m, md.facets[cap_b], w) * H
    return LaplaceResult(dim, H, Q, V, float(S[0]), area_b, lv, S, xl + x0, float(mean_path + x0), V1D,
                         branch_counts(m, pv, np.linspace(0.01, 0.99, n_branch_levels)), ib.N, it, rr, m, pv,
                         True, md.stats.get("plane", (2, 0))[0], x0, w)


def iso_measures(p, t, v, levels, thick=None) -> np.ndarray:
    """iso_measure for many levels: each level only looks at the elements that cross it (same result, a fraction
    of the work on a large mesh). thick: each element's piece times its thickness."""
    tv = v[t]
    lo, hi = tv.min(0), tv.max(0)
    order = np.argsort(lo, kind="stable")
    lo_s = lo[order]
    out = np.zeros(len(levels))
    for i, c in enumerate(levels):
        cand = order[:np.searchsorted(lo_s, c, side="left")]   # elements starting below c ...
        sub = cand[hi[cand] > c]                               # ... and ending above it
        if len(sub):
            out[i] = iso_measure(p, t[:, sub], v, c, None if thick is None else np.asarray(thick)[sub])
    return out


def iso_measure(p, t, v, c, thick=None):
    """Exact length (triangles) or area (tetrahedra) of the iso-contour v = c of a piecewise-linear field. thick:
    each element's piece times its thickness."""
    pc = _iso_pieces(p, t, v, c)
    return pc.sum() if thick is None else float(pc @ np.asarray(thick, float))


def _iso_pieces(p, t, v, c) -> np.ndarray:
    """Each element's piece of the iso-contour v = c; c a level or one per element."""
    c = np.broadcast_to(np.asarray(c, float), (t.shape[1],))
    return _iso_len(p, t, v, c) if t.shape[0] == 3 else _iso_area(p, t, v, c)


def _iso_len(p, t, v, c):
    V = v[t]
    X = p[:, t]
    ab = V > c
    out = np.zeros(t.shape[1])
    for lone in range(3):
        o = [q for q in range(3) if q != lone]
        msk = (ab[lone] != ab[o[0]]) & (ab[lone] != ab[o[1]])
        P = []
        for q in o:
            a, b = V[lone, msk], V[q, msk]
            w = (c[msk] - a) / (b - a)
            P.append(X[:, lone, msk] + w * (X[:, q, msk] - X[:, lone, msk]))
        out[msk] = np.linalg.norm(P[0] - P[1], axis=0)
    return out


def _iso_area(p, t, v, c):
    V = v[t]
    X = p[:, t]
    above = V > c
    na = above.sum(0)
    A = np.zeros(t.shape[1])

    def ip(i, j, sel):
        a, b = V[i, sel], V[j, sel]
        s = (c[sel] - a) / (b - a)
        return X[:, i, sel] + s * (X[:, j, sel] - X[:, i, sel])

    for k in (1, 3):                                   # one vertex isolated -> triangle
        sel = np.where(na == k)[0]
        if not len(sel):
            continue
        iso = np.argmax(above[:, sel], 0) if k == 1 else np.argmin(above[:, sel], 0)
        for lone in range(4):
            s2 = sel[iso == lone]
            if not len(s2):
                continue
            P = [ip(lone, o, s2) for o in range(4) if o != lone]
            A[s2] = 0.5 * np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0], axis=0), axis=0)
    sel = np.where(na == 2)[0]
    for pair in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]:   # two and two -> quadrilateral
        lo = list(pair)
        hi = [q for q in range(4) if q not in pair]
        s2 = sel[np.all(~above[lo][:, sel], 0)]
        if not len(s2):
            continue
        a, b = lo
        cc, d = hi
        P = [ip(a, cc, s2), ip(a, d, s2), ip(b, d, s2), ip(b, cc, s2)]
        A[s2] = 0.5 * np.linalg.norm(np.cross(P[2] - P[0], P[3] - P[1], axis=0), axis=0)
    return A


PIECE_FLUX = float(__import__("os").environ.get("SOLIDWAVES_T1_PIECE_FLUX", "0.05"))   # block N: a piece of an
#                                      iso-level counts when it carries this share of the flow (0: every piece, as before)


def grad_norm_p1(p, t, v) -> np.ndarray:
    """|grad v| per element of a piecewise-linear field (vertex values v)."""
    X = p[:, t]
    E = np.transpose(X[:, 1:, :] - X[:, :1, :], (2, 1, 0))   # (ne, d, d): rows edges from vertex 0
    dv = (np.asarray(v, float)[t[1:]] - np.asarray(v, float)[t[0]]).T
    ok = np.abs(np.linalg.det(E)) > 1e-30
    g = np.zeros_like(dv)
    g[ok] = np.linalg.solve(E[ok], dv[ok][..., None])[..., 0]
    return np.linalg.norm(g, axis=1)


def level_pieces(m, pv, c, gn=None, share: float = PIECE_FLUX):
    """The pieces of the iso-level pv = c that carry the flow: (labels per crossing element, crossing element
    indices, flux share per piece, the pieces kept). A piece is the crossing elements joined across facets. Its
    flux is its iso-surface's area times |grad phi|, per element. Block N (B-251): a piece with less than `share`
    of the level's flux is not a passage. Such pieces are the mesh's own: a level grazing a wall or a corner
    breaks off a sliver, and two mirror twins meshed apart counted 7 and 1 paths. A real passage beside another
    carries its share. A pocket beside the flow carries none: in potential flow no iso-surface can close off
    air that has no other opening, so the pocket's air holds volume only (to_profile keeps it)."""
    tv = pv[m.t]
    lo, hi = tv.min(0), tv.max(0)
    cr = (lo < c) & (hi > c)
    idx = np.nonzero(cr)[0]
    if not len(idx):
        return np.zeros(0, int), idx, np.zeros(0), np.zeros(0, bool)
    f2t = m.f2t
    inner = f2t[1] >= 0
    a, b = f2t[0][inner], f2t[1][inner]
    at = np.full(m.nelements, -1)
    at[idx] = np.arange(len(idx))
    k = cr[a] & cr[b]
    G = sp.coo_matrix((np.ones(int(k.sum())), (at[a[k]], at[b[k]])), shape=(len(idx),) * 2)
    n, lab = csg.connected_components(G, directed=False)
    g = (gn if gn is not None else grad_norm_p1(m.p, m.t, pv))[idx]
    w = _iso_pieces(m.p, m.t[:, idx], pv, c) * g
    fl = np.bincount(lab, weights=w, minlength=n)
    tot = float(fl.sum())
    frac = fl / tot if tot > 0 else np.full(n, 1.0 / n)
    return lab, idx, frac, frac >= share


def branch_counts(m, pv, levels):
    """Number of pieces of each iso-level that carry the flow (level_pieces: at least PIECE_FLUX of it each)."""
    gn = grad_norm_p1(m.p, m.t, pv)
    return [int(level_pieces(m, pv, c, gn)[3].sum()) for c in levels]


DIVIDE_DL = 0.05                     # block N: passages that split and join again, summed as one divided duct while
#                                      their lengths differ by at most this share of the line (passage_rule)
BAND_MIN = 0.01                      # a passage holds at least this share of its band's air


def passage_rule(m, pv, levels, counts, length: float) -> dict:
    """Block N, one rule for flow that divides (B-252, B-250): where the iso-levels are in several pieces that carry
    the flow, the air of that band of potential falls into passages. Each passage's length is the one of a uniform
    duct with its air V and its share of the flow's energy E over its potential step dphi: dphi sqrt(V / E). That
    is Tier 1's own rule (to_profile), on the passage alone, so a passage that wanders round a brace, a motor proxy
    or a shelf reads its acoustic length, not a centreline. Passages whose lengths agree within DIVIDE_DL of the
    line's length are one divided duct, summed exactly by one area profile. Summing passages that differ by dL
    puts their phase difference k dL into one path: at 5 % of the line it stays under 1 % on the line's first
    three modes. Passages that differ more are parallel paths, a setup error. Passages ending at different
    surfaces of one end, several mouths of one horn, follow the same rule. Returns dict(divided, bands=[dict(lo,
    hi, lengths, through)], dL: the largest difference over the line's length)."""
    levels = np.asarray(levels, float)
    many = np.asarray(counts) >= 2
    if not many.any() or length <= 0:
        return dict(divided=False, bands=[], dL=0.0)
    dl = float(np.diff(levels).mean()) if len(levels) > 1 else 0.02
    runs, i = [], 0
    while i < len(many):
        if many[i]:
            j = i
            while j + 1 < len(many) and many[j + 1]:
                j += 1
            lo_, hi_ = levels[i], levels[j]              # the levels in pieces; one reaching an end runs to it
            runs.append((0.0 if i == 0 else lo_ - (dl / 2 if i == j else 0.0),
                         1.0 if j == len(levels) - 1 else hi_ + (dl / 2 if i == j else 0.0)))
            i = j + 1
        else:
            i += 1
    vol = _measures(m.p, m.t)
    gn = grad_norm_p1(m.p, m.t, pv)
    tv = pv[m.t]
    lo_e, hi_e, me = tv.min(0), tv.max(0), tv.mean(0)
    f2t = m.f2t
    inner = f2t[1] >= 0
    fa, fb = f2t[0][inner], f2t[1][inner]
    bands, worst, ok = [], 0.0, True
    for a, b in runs:
        sel = (me > a) & (me < b)
        idx = np.nonzero(sel)[0]
        if len(idx) < 2:
            continue
        at = np.full(m.nelements, -1)
        at[idx] = np.arange(len(idx))
        k = sel[fa] & sel[fb]
        G = sp.coo_matrix((np.ones(int(k.sum())), (at[fa[k]], at[fb[k]])), shape=(len(idx),) * 2)
        n, lab = csg.connected_components(G, directed=False)
        V = np.bincount(lab, weights=vol[idx], minlength=n)
        E = np.bincount(lab, weights=vol[idx] * gn[idx] ** 2, minlength=n)
        plo = np.full(n, np.inf)
        phi_ = np.full(n, -np.inf)
        np.minimum.at(plo, lab, lo_e[idx])
        np.maximum.at(phi_, lab, hi_e[idx])
        big = V >= BAND_MIN * V.sum()
        if big.sum() < 2:
            continue
        span = np.minimum(phi_, b) - np.maximum(plo, a)
        through = (plo <= a + dl) & (phi_ >= b - dl)
        L = np.where(E > 0, span * np.sqrt(V / np.maximum(E, 1e-300)), np.inf)
        Lb, tb = L[big], through[big]
        dL = float((Lb.max() - Lb.min()) / length) if np.all(np.isfinite(Lb)) else np.inf
        worst = max(worst, dL)
        ok = ok and bool(tb.all()) and dL <= DIVIDE_DL
        bands.append(dict(lo=float(a), hi=float(b), lengths=[float(x) for x in Lb], through=[bool(x) for x in tb]))
    return dict(divided=bool(ok and bands), bands=bands, dL=float(worst))


def _measures(p, t) -> np.ndarray:
    """Area (triangles) or volume (tetrahedra) of each element."""
    X = p[:, t]
    if t.shape[0] == 3:
        return 0.5 * np.abs((X[0, 1] - X[0, 0]) * (X[1, 2] - X[1, 0]) - (X[0, 2] - X[0, 0]) * (X[1, 1] - X[1, 0]))
    return np.abs(np.linalg.det(np.einsum("ijk->kij", X[:, 1:] - X[:, :1]))) / 6


def _share_below(a, c):
    """Each element's share of its measure where the linear field is below c: a (d + 1, n) vertex values sorted
    ascending per element, c one level. Exact for a linear field: a corner simplex cut off at one vertex, and for a
    tetrahedron with two vertices on each side the prism between them as three tetrahedra. Ties need no care: every
    denominator pairs a vertex below c with one at or above it."""
    nb = (a < c).sum(0)
    out = (nb == a.shape[0]).astype(float)
    if a.shape[0] == 3:
        s = nb == 1
        out[s] = (c - a[0, s]) ** 2 / ((a[1, s] - a[0, s]) * (a[2, s] - a[0, s]))
        s = nb == 2
        out[s] = 1 - (a[2, s] - c) ** 2 / ((a[2, s] - a[0, s]) * (a[2, s] - a[1, s]))
        return out
    s = nb == 1
    out[s] = (c - a[0, s]) ** 3 / ((a[1, s] - a[0, s]) * (a[2, s] - a[0, s]) * (a[3, s] - a[0, s]))
    s = nb == 3
    out[s] = 1 - (a[3, s] - c) ** 3 / ((a[3, s] - a[0, s]) * (a[3, s] - a[1, s]) * (a[3, s] - a[2, s]))
    s = nb == 2
    t02 = (c - a[0, s]) / (a[2, s] - a[0, s])
    t03 = (c - a[0, s]) / (a[3, s] - a[0, s])
    t12 = (c - a[1, s]) / (a[2, s] - a[1, s])
    t13 = (c - a[1, s]) / (a[3, s] - a[1, s])
    out[s] = t02 * t03 + t03 * t12 * (1 - t02) + t12 * t13 * (1 - t03)
    return out


def volume_below(p, t, v, levels, thick=None) -> np.ndarray:
    """The measure of the air where the piecewise-linear field v (vertex values) is below each level, exact (block
    M): the elements wholly below summed, each element across a level cut by it (_share_below). thick: each element's
    measure times its thickness."""
    vol = _measures(p, t) if thick is None else _measures(p, t) * np.asarray(thick, float)
    a = np.sort(np.asarray(v, float)[t], axis=0)
    lo, hi = a[0], a[-1]
    oh = np.argsort(hi, kind="stable")
    full = np.r_[0.0, np.cumsum(vol[oh])]
    ol = np.argsort(lo, kind="stable")
    lo_s = lo[ol]
    out = np.zeros(len(levels))
    for i, c in enumerate(np.asarray(levels, float)):
        k = int(np.searchsorted(hi[oh], c, side="right"))     # elements wholly at or below c
        cand = ol[:np.searchsorted(lo_s, c, side="left")]      # elements starting below c ...
        sub = cand[hi[cand] > c]                               # ... and ending above it
        out[i] = full[k] + (float(vol[sub] @ _share_below(a[:, sub], c)) if len(sub) else 0.0)
    return out


def true_volume_bins(res: LaplaceResult, edges, ns: int | None = None):
    """Volume of air between consecutive potential levels, exact for the P1 field on the vertices (volume_below).
    The first and last bins take all the air below and above the inner edges, so the bins add up to the mesh's
    volume. Block M: before, each element was sampled on a barycentric lattice, and bins narrower than an element
    scattered either side of their volume (BANDPASS3's port: 169 of 300 bins empty). ns: not used."""
    p, t, v = res.mesh.p, res.mesh.t, np.asarray(res.phi, float)[:res.mesh.p.shape[1]]
    w = getattr(res, "thickness", None)
    total = float(_measures(p, t).sum() if w is None else _measures(p, t) @ np.asarray(w, float))
    cum = np.r_[0.0, volume_below(p, t, v, np.asarray(edges, float)[1:-1], w), total]
    return np.maximum(np.diff(cum), 0.0) * res.depth


def to_profile(res: LaplaceResult, nseg: int = 300, volume_correction: bool = True, perimeter=None,
               entry_mass: float = 0.0, exit_mass: float = 0.0) -> AreaProfile:
    """Turn the extraction into the 1D segment model used by Tier 1.

    Block M, one rule for every line, 2.5D and 3D: each of the nseg bins of equal potential step keeps the air it
    holds, v, and its share of the flow's inertance, mu = dphi / Q (int dx / S). Its segment is the one uniform duct
    with both: S = sqrt(v / mu), dx = sqrt(v mu). The line's volume and its acoustic mass rho / Q are then exact,
    and no air is left outside the profile. Before, S was the iso-surface's area and dx = S dphi / Q. That keeps
    the mass, but where the flow is uneven across a section the volume falls short (S^2 / Q <= v, Cauchy-Schwarz):
    the outer side of a bend, a corner, a pocket beside the flow. 5-14 % of a line's air sat in shunt
    compliances beside the profile (B-264), and the line read short (B-177: TH2 3.42 against 3.62 m). The ends need
    no special area: an end segment is the air of its own bin, so a rim, a knife edge or a flange at the end face
    sets no area (B-253). A closed line's dead end behind phi = 0 keeps its estimate: volume in the first bin, mass
    x0 / S there. SOLIDWAVES_T1_CONSERVE=0: the iso-surface profile with the shunt volumes, as before.

    perimeter: callable S -> wetted perimeter for the boundary-layer loss (None = lossless segments).
    """
    if CONSERVE and volume_correction:
        return _conserving_profile(res, nseg, perimeter, entry_mass, exit_mass)
    lv = np.r_[0, res.levels, 1]
    S = np.r_[res.S[0], res.S, res.S[-1]]
    xl = np.r_[0, np.cumsum(0.5 * (S[1:] + S[:-1]) * np.diff(lv))] / res.Q
    xl[1:] += getattr(res, "x0", 0.0)                  # a closed line: the dead end behind phi = 0 lengthens the start
    edges = np.linspace(0, 1, nseg + 1)
    xe = np.interp(edges, lv, xl)
    Se = np.array([np.mean(np.interp(np.linspace(a, b, 9), lv, S)) for a, b in zip(edges[:-1], edges[1:])])
    if getattr(res, "closed", False):                  # a closed end that narrows to a point (a wedge tip): the levels
        Se = np.maximum(Se, 0.05 * float(np.median(Se)))   # there are tiny; their true volume stays (extra volume)
    dx = np.diff(xe)
    dV1 = Se * dx
    vb = getattr(res, "vol_bins", None)               # a cached extraction carries its volume bins (no mesh)
    if vb is None or len(vb) != nseg:
        vb = true_volume_bins(res, edges) if volume_correction else None
    extra = (vb - dV1) if volume_correction else None
    P = None if perimeter is None else perimeter(Se)
    return AreaProfile(dx, Se, P, extra, entry_mass,
                       dict(V_1D=float(dV1.sum()), V_true=float(res.V), L_eff=res.L_eff, Q=res.Q), exit_mass)


def _path_xl(res: LaplaceResult):
    lv = np.r_[0, res.levels, 1]
    S = np.r_[res.S[0], res.S, res.S[-1]]
    xl = np.r_[0, np.cumsum(0.5 * (S[1:] + S[:-1]) * np.diff(lv))] / res.Q
    xl[1:] += float(getattr(res, "x0", 0.0) or 0.0)
    return lv, S, xl


def path_x(res: LaplaceResult, phi) -> np.ndarray:
    """The drawn length along the line at potential phi: int S_iso dphi / Q from end a, plus a closed line's dead end.
    It follows the passage as a user measures it. The 1D model's own length (to_profile) also counts the air of
    pockets and corners beside the flow, so it reads longer where the passage has them (B-269)."""
    lv, _, xl = _path_xl(res)
    return np.interp(np.asarray(phi, float), lv, xl)


def path_section(res: LaplaceResult, nseg: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """The passage's own sections along its drawn length: dx and the iso-surface area S per bin. Geometric measures
    read these: the length shown, a fold's expansion, the widest section. The 1D model's S also holds the air beside
    the flow, which is no section of the passage."""
    lv, S, xl = _path_xl(res)
    edges = np.linspace(0, 1, nseg + 1)
    Se = np.array([np.mean(np.interp(np.linspace(a, b, 9), lv, S)) for a, b in zip(edges[:-1], edges[1:])])
    return np.diff(np.interp(edges, lv, xl)), Se


CONSERVE = __import__("os").environ.get("SOLIDWAVES_T1_CONSERVE", "1") != "0"   # block M: to_profile conserves volume
VOLUME_VERSION = 1                   # and mass (_conserving_profile). Hashed into the line job's key: the exact bins
VOLUME_FLOOR = 1e-6                  # a bin's volume at least this share of the mean (a bin holds air wherever the
#                                      potential is continuous: a guard only)


def body_inertance(res) -> list:
    """B-310: [(phi_lo, phi_hi, inertance (1/m))] of the bodies in a 2.5D line (tier1.body_line_mass): from the
    extraction, or from its stored record's how."""
    out = getattr(res, "body_mu", None)
    if out is None:
        out = (getattr(res, "how", None) or {}).get("body_mu")
    return [tuple(float(v) for v in x) for x in (out or [])]


def _conserving_profile(res, nseg: int, perimeter, entry_mass: float, exit_mass: float) -> AreaProfile:
    """to_profile's block M rule: per bin of equal potential step, S = sqrt(v / mu) and dx = sqrt(v mu)."""
    edges = np.linspace(0, 1, nseg + 1)
    vb = getattr(res, "vol_bins", None)               # a cached extraction carries its volume bins (no mesh)
    if vb is None or len(vb) != nseg:
        vb = true_volume_bins(res, edges)
    v = np.asarray(vb, float)
    v = np.maximum(v, VOLUME_FLOOR * max(float(v.mean()), 1e-30))
    mu = np.diff(edges) / float(res.Q)
    x0 = float(getattr(res, "x0", 0.0) or 0.0)
    if x0 > 0 and len(res.S):                          # a closed line: the dead end behind phi = 0
        mu[0] += x0 / max(float(res.S[0]), 1e-12)
    for lo, hi, dmu in body_inertance(res):            # B-310: a body's 3D mass in the flow, over the potentials
        w = np.clip(np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo), 0.0, None)   # its cells span
        if w.sum() <= 0:
            w = ((edges[:-1] <= lo) & (lo <= edges[1:])).astype(float)
        mu += dmu * w / max(w.sum(), 1e-30)
    S = np.sqrt(v / mu)
    dx = np.sqrt(v * mu)
    P = None if perimeter is None else perimeter(S)
    return AreaProfile(dx, S, P, np.zeros(nseg), entry_mass,
                       dict(V_1D=float(v.sum()), V_true=float(res.V), L_eff=res.L_eff, Q=res.Q,
                            V_iso=float(getattr(res, "V1D", 0.0) or 0.0)), exit_mass)
