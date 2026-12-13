"""The FEM field of a Tier 2 space between its terminals (the 3D pressure / velocity view, the Line tab).

The FEM sweep (tier2._sweep) keeps, per frequency, the pressure solution for a unit volume velocity out of the air
through each terminal (the columns of Interior.solve's P). The field of a solved network at that frequency is their
superposition with the terminal volume velocities of the N-port, U_out = -Y p (Y = -Z^-1 symmetrised, as in the
network; p the terminal node pressures of the Tier 1 result):

    p(x) = sum_j P_j(x) U_out_j        u_t(x) = -grad p(x) . t / (j omega rho)

Storage of a run's field in the session (the project file keeps the saved analyses' fields: project.write_field, a
field per frequency read back memory-mapped), in this order: the solution vectors and the mesh in RAM when they fit
the cap (FIELD_CAP for one run; complex64); on disk (a memmap .npy in the session's cache directory, design
section 6) when a store path is given and the file fits min(DISK_CAP, DISK_SHARE of the free disk); else the values
and gradients at the sample points known at run time (the paths' centreline points); none without any. A disk store
is deleted when a new field replaces it (remove_store) and at the exit of the process that opened it (the window; not the
worker that wrote it). Points are located in the mesh once per point set (the probe matrices do
not depend on the frequency), so a frequency costs one sparse product per piece.
"""
from __future__ import annotations

import atexit
import hashlib
import os
import weakref

import numpy as np

from .meshing import is_curved

ON_MESH = ("mesh", "disk", "rom")    # field modes kept on the whole mesh (slices, probes, modes); "points": samples
FIELD_CAP = 200e6                    # bytes of one run's field in memory (Keeper); larger: on disk or at points
BUDGET_SHARE = 0.25                  # the session's fields in memory (the Analysis tab's budget): this share of the
BUDGET_MAX = 2e9                     # free memory at start, at most this (the user, 19.11; Settings > Tier 2)


def default_budget() -> float:
    """Bytes of FEM fields the window holds in memory by default: a quarter of the free memory, at most 2 GB."""
    from .extract_jobs import available_memory
    return float(min(BUDGET_MAX, BUDGET_SHARE * available_memory()))
DISK_CAP = 8e9                       # bytes of one disk store at most ...
DISK_SHARE = 0.3                     # ... and at most this share of the free disk
_STORES: set = set()                 # disk stores opened by this process (FemField): deleted at its exit. The worker
                                     # process that writes a store does not register it: its exit would delete the
                                     # file before the window opens it


def disk_limit(path) -> float:
    """Bytes a disk store at `path` may take: min(DISK_CAP, DISK_SHARE x the free space there)."""
    import shutil
    d = os.path.dirname(os.path.abspath(str(path))) or "."
    try:
        os.makedirs(d, exist_ok=True)
        free = shutil.disk_usage(d).free
    except OSError:
        return 0.0
    return float(min(DISK_CAP, DISK_SHARE * free))


def remove_store(field_or_path) -> bool:
    """Delete a disk store (a FemField, a field dict of mode "disk", or its path): replaced, a new project and exit. A
    FemField's memmap is closed first (Windows cannot delete a mapped file). A file that cannot be deleted now stays
    registered and is tried again at exit. True when no file is left."""
    if isinstance(field_or_path, FemField):
        field_or_path.close()
        field_or_path = field_or_path.data
    path = field_or_path.get("path") if isinstance(field_or_path, dict) else field_or_path
    if not path:
        return True
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError:
        _STORES.add(str(path))
        return False
    _STORES.discard(str(path))
    return True


_OPEN = weakref.WeakSet()             # FemFields holding a disk store open (closed before the files go at exit)


@atexit.register
def _remove_all():
    for fld in list(_OPEN):
        fld.close()
    for p in list(_STORES):
        remove_store(p)


SESSION_PREFIX = "solidwaves-tier2-"        # a window's folder for stores and meshes: <temp>/solidwaves-tier2-<pid>


def pid_alive(pid: int) -> bool:
    """Whether a process runs (POSIX: signal 0; Windows: OpenProcess + wait, never os.kill, which ends it there)."""
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:                          # another user's process: it runs
            return True
        return True
    import ctypes
    k32 = ctypes.windll.kernel32                         # type: ignore[attr-defined]
    h = k32.OpenProcess(0x00100000, False, int(pid))     # SYNCHRONIZE
    if not h:
        return False
    try:
        return k32.WaitForSingleObject(h, 0) == 0x102    # WAIT_TIMEOUT: still running
    finally:
        k32.CloseHandle(h)


def sweep_sessions(tmp=None) -> list[str]:
    """Delete the session folders (SESSION_PREFIX<pid>) of windows that no longer run (a crash or a killed process
    leaves them: one Bandpass_box field is 459 MB). Returns the folders deleted."""
    import shutil
    import tempfile
    tmp = str(tmp or tempfile.gettempdir())
    out = []
    try:
        names = os.listdir(tmp)
    except OSError:
        return out
    for n in names:
        pid = n[len(SESSION_PREFIX):]
        if not n.startswith(SESSION_PREFIX) or not pid.isdigit() or int(pid) == os.getpid() or pid_alive(int(pid)):
            continue
        p = os.path.join(tmp, n)
        shutil.rmtree(p, ignore_errors=True)
        if not os.path.exists(p):
            out.append(p)
    return out


def remove_session(folder) -> None:
    """At exit: the open stores closed and deleted first (Windows cannot delete a mapped file), then the folder."""
    import shutil
    _remove_all()
    shutil.rmtree(str(folder), ignore_errors=True)


OUTSIDE_TOL = 0.25                   # a point counts as in the mesh when its barycentric coordinates are > -this
K_NEAR = 16                          # candidate elements per point (nearest centroids)
CURVED_TRIES = 4                     # a curved mesh: candidates tried by Newton's method per point


def field_bytes(ndof: int, nterm: int, nf: int) -> int:
    return int(ndof) * int(nterm) * int(nf) * 8                 # complex64


class Probe:
    """Values and gradients of an FEM function (P1 / P2 tetrahedra) at points: sparse matrices on the DOF vector."""

    def __init__(self, p, t, order: int = 2, curved: bool = False):
        from scipy.spatial import cKDTree
        from skfem import Basis, ElementTetP1, ElementTetP2, MeshTet, MeshTet2
        p, t = np.asarray(p, float), np.asarray(t, np.int64)
        self.curved = bool(curved)                               # p: a curved mesh's doflocs (vertices, mid-edge nodes)
        self.mesh = MeshTet2(p, t) if self.curved else MeshTet(p, t)
        self.elem = ElementTetP2() if int(order) == 2 else ElementTetP1()
        self.basis = Basis(self.mesh, self.elem, intorder=1)
        self.N = int(self.basis.N)
        P, T = self.mesh.p[:, :self.mesh.nvertices], self.mesh.t
        self.x0 = P[:, T[0]].T                                   # (ne, 3)
        J = np.stack([P[:, T[k]].T - self.x0 for k in (1, 2, 3)], axis=2)   # (ne, 3, 3): columns x1-x0, ...
        self.invJ = np.linalg.inv(J)
        self.tree = cKDTree(P[:, T].mean(axis=1).T)

    def locate(self, X):
        """(element, reference coordinates (n, 3), inside mask) per point X (n, 3) m: the candidate element with the
        largest smallest barycentric coordinate; a point slightly outside the mesh is moved onto that element."""
        X = np.asarray(X, float).reshape(-1, 3)
        k = min(K_NEAR, len(self.x0))
        _, cand = self.tree.query(X, k=k)
        cand = np.asarray(cand).reshape(len(X), k)
        R = np.einsum("nkij,nkj->nki", self.invJ[cand], X[:, None, :] - self.x0[cand])   # (n, k, 3)
        lam = np.concatenate([1 - R.sum(axis=2, keepdims=True), R], axis=2)               # (n, k, 4)
        score = lam.min(axis=2)
        best = np.argmax(score, axis=1)
        rows = np.arange(len(X))
        cells = cand[rows, best]
        L = lam[rows, best]
        best_s = score[rows, best]
        if self.curved and len(X):                               # the isoparametric map: Newton from the straight
            top = np.argsort(-score, axis=1)                     # guess, candidates in the order of their straight
            best_s = np.full(len(X), -np.inf)                    # score until one holds the point (a point near a
            todo = rows                                          # curved wall can lie outside its straight cell;
            for j in range(k):                                   # one on a face shared by several cells scores 0
                cj = cand[todo, top[todo, j]]                    # in each, and the curved cell holding it can be
                Lj = self._newton(X[todo], cj, lam[todo, top[todo, j]])   # further down the list than CURVED_TRIES)
                sj = Lj.min(axis=1)
                better = sj > best_s[todo]
                cells[todo] = np.where(better, cj, cells[todo])
                L[todo] = np.where(better[:, None], Lj, L[todo])
                best_s[todo] = np.where(better, sj, best_s[todo])
                todo = todo[best_s[todo] < -1e-9]
                if not len(todo):
                    break
        ok = best_s > -OUTSIDE_TOL
        L = np.clip(L, 0, None)
        L /= L.sum(axis=1, keepdims=True)
        return cells, L[:, 1:], ok

    def _newton(self, X, cells, L, iters: int = 12, tol: float = 1e-12):
        """Barycentric coordinates (n, 4) of points X in their curved cells: x = F(R) solved for R by Newton's method
        from the straight tetrahedron's coordinates L."""
        mp = self.basis.mapping
        R = L[:, 1:].T[:, :, None].copy()                        # (3, n, 1)
        for _ in range(iters):
            r = X.T[:, :, None] - mp.F(R, tind=cells)              # (3, n, 1)
            J = mp.DF(R, tind=cells)                             # (3, 3, n, 1)
            dR = np.linalg.solve(np.transpose(J[:, :, :, 0], (2, 0, 1)), r[:, :, 0].T[:, :, None])[:, :, 0]
            R[:, :, 0] += dR.T
            if np.abs(dR).max() < tol:
                break
        R = R[:, :, 0].T
        out = np.column_stack([1 - R.sum(axis=1), R])
        bad = ~np.isfinite(out).all(axis=1)                      # (far outside: the straight coordinates)
        out[bad] = L[bad]
        return out

    @property
    def curved_cells(self) -> np.ndarray:
        """(ne,) bool: the cells with a mid-edge node off its straight midpoint (a curved mesh's boundary layer; all
        False for straight tetrahedra). Their reference coordinates need the isoparametric map (_newton)."""
        cc = getattr(self, "_curved_cells", None)
        if cc is None:
            m = self.mesh
            cc = np.zeros(m.nelements, bool)
            if self.curved:
                P = m.p[:, :m.nvertices]
                mid = 0.5 * (P[:, m.edges[0]] + P[:, m.edges[1]])
                off = np.linalg.norm(m.doflocs[:, m.nvertices:m.nvertices + m.edges.shape[1]] - mid, axis=0)
                tol = 1e-9 * max(float(np.ptp(P, axis=1).max()), 1e-9)
                cc = (off > tol)[m.t2e].any(axis=0)
            self._curved_cells = cc
        return cc

    def reference(self, X, cells):
        """(cells (n,), reference coordinates (n, 3)) of points X (n, 3) given the straight cell each lies in (a plane
        cut): the straight tetrahedron's affine inverse; in a curved cell the isoparametric map's (Newton), and a point
        the curved cell does not hold (its neighbour bulges over it) is located among the nearby cells (locate). The
        coordinates are clipped onto the cell (a point beyond a curved wall that bulges in: the wall's value)."""
        X = np.asarray(X, float).reshape(-1, 3)
        cells = np.array(cells, np.int64)
        R = np.einsum("nij,nj->ni", self.invJ[cells], X - self.x0[cells])
        if self.curved and len(cells):
            c = np.nonzero(self.curved_cells[cells])[0]
            if len(c):
                L = self._newton(X[c], cells[c], np.column_stack([1 - R[c].sum(axis=1), R[c]]))
                R[c] = L[:, 1:]
                out = c[L.min(axis=1) < -1e-9]
                if len(out):
                    c2, R2, _ok = self.locate(X[out])
                    L2 = np.column_stack([1 - R2.sum(axis=1), R2])
                    Ln = self._newton(X[out], c2, L2)       # (locate clips: its own score again)
                    good = Ln.min(axis=1) > L[np.searchsorted(c, out)].min(axis=1)
                    cells[out[good]], R[out[good]] = c2[good], Ln[good, 1:]
        R = np.clip(R, 0.0, 1.0)
        over = R.sum(axis=1)
        return cells, np.where((over > 1)[:, None], R / np.maximum(over, 1e-30)[:, None], R)

    def matrices(self, X):
        """(V, (Gx, Gy, Gz), inside) for points X (n, 3): p = V @ u, grad p = (Gx @ u, ...)."""
        cells, R, ok = self.locate(X)
        V, G = self.matrices_at(cells, R)
        return V, G, ok

    def matrices_at(self, cells, R):
        """(V, (Gx, Gy, Gz)) for points given by their element (n,) and reference coordinates there (n, 3): the
        values of that element's DOFs only (a point on a split diaphragm takes the side of its own element)."""
        from scipy.sparse import csr_matrix
        cells = np.asarray(cells, np.int64)
        R = np.asarray(R, float).reshape(-1, 3)
        n = len(cells)
        if not n:
            z = csr_matrix((0, self.N))
            return z, (z, z, z)
        Xr = R.T[:, :, None]                                      # (3, n, 1) reference points
        dofs = self.basis.element_dofs[:, cells]                 # (nb, n)
        vals, grads = [], []
        for j in range(self.basis.Nbfun):
            df = self.elem.gbasis(self.basis.mapping, Xr, j, tind=cells)[0]
            vals.append(np.asarray(df.value).reshape(n))
            grads.append(np.asarray(df.grad).reshape(3, n))
        rows = np.tile(np.arange(n), self.basis.Nbfun)
        cols = dofs.ravel()                                      # (nb, n) row-major: basis j, point i
        V = csr_matrix((np.concatenate(vals), (rows, cols)), shape=(n, self.N))
        G = tuple(csr_matrix((np.concatenate([g[d] for g in grads]), (rows, cols)), shape=(n, self.N))
                  for d in range(3))
        return V, G


class Keeper:
    """Collects the field during a sweep (tier2._sweep): I the fem.Interior, nf the frequencies to come. Decided
    before the first frequency: the solution vectors (complex64) when they fit the budget, else the values and
    gradients at the points (n, 3) m, else nothing (note says why). add(P) per solved frequency; result()."""

    def __init__(self, I, nf: int, order: int, points=None, budget: float = FIELD_CAP, store=None, defer: bool = False):
        import skfem
        self.I, self.order, self.note = I, int(order), ""
        nt = len(I.terminals)
        ones = skfem.asm(skfem.LinearForm(lambda v, w: v), I.ib)
        self.wmean = ones / max(float(ones.sum()), 1e-30)
        self.means, self.sols, self.Pv, self.G = [], [], [], []
        size = field_bytes(I.ib.N, nt, nf)
        X = None if points is None else np.asarray(points, float).reshape(-1, 3)
        self.store = None
        self.budget, self.X, self.store_path = budget, X, store
        if defer:                                                 # the reduced model: decided by rom()
            self.mode = "pending"
        elif size <= budget:
            self.mode = "mesh"
        elif store and size <= disk_limit(store):
            self.mode = "disk"
            self.store = str(store)
            self.mm = np.lib.format.open_memmap(self.store, mode="w+", dtype=np.complex64, shape=(int(nf), int(I.ib.N), int(nt)))
            self.k = 0                                            # (not in _STORES: see there)
        elif X is not None and len(X):
            self.mode = "points"
            self.X = X
            self.V, self.Gm, self.ok = Probe(I.ib.mesh.p, I.ib.mesh.t, self.order,
                                             curved=is_curved(I.ib.mesh)).matrices(X)
        else:
            self.mode = None
            self.note = (f"{size / 1e6:.0f} MB is above the {FIELD_CAP / 1e6:.0f} MB limit and no path lines were "
                         "known at run time")

    def rom(self, V, Y):
        """The reduced model's field (tier2_rom.Reduced.field): P(f_k) = V @ Y[k], V (ndof, r) float64, Y (nf, r, nt)
        complex. Kept as V and Y ("rom": V x 8 B + Y, a fraction of the per-frequency field) in memory within the budget,
        else V in the disk store (np.save; opened as a memmap), else the values and gradients at the points, else
        nothing (note says why)."""
        V, Y = np.asarray(V, float), np.asarray(Y, complex)
        self.V_rom, self.Y_rom = V, Y
        self.means = list((self.wmean @ V) @ Y)                   # (nf, nt)
        size = int(V.nbytes + Y.nbytes)
        if size <= self.budget:
            self.mode = "rom"
        elif self.store_path and V.nbytes <= disk_limit(self.store_path):
            self.mode = "rom"
            self.store = str(self.store_path)
            np.save(self.store, V)
        elif self.X is not None and len(self.X):
            self.mode = "points"
            Pm, Gm, self.ok = Probe(self.I.ib.mesh.p, self.I.ib.mesh.t, self.order,
                                    curved=is_curved(self.I.ib.mesh)).matrices(self.X)
            PV, GV = Pm @ V, [g @ V for g in Gm]
            self.Pv = [np.asarray(PV @ Y[k], np.complex64) for k in range(len(Y))]
            self.G = [np.array([g @ Y[k] for g in GV], np.complex64) for k in range(len(Y))]
        else:
            self.mode = None
            self.note = (f"{size / 1e6:.0f} MB is above the {self.budget / 1e6:.0f} MB limit and no path lines were "
                         "known at run time")

    def add(self, P):
        if self.mode is None:
            return
        self.means.append(self.wmean @ P)
        if self.mode == "mesh":
            self.sols.append(np.asarray(P, np.complex64))
        elif self.mode == "disk":
            self.mm[self.k] = np.asarray(P, np.complex64)
            self.k += 1
        else:
            self.Pv.append(np.asarray(self.V @ P, np.complex64))
            self.G.append(np.array([g @ P for g in self.Gm], np.complex64))

    def result(self, f) -> tuple[dict | None, str]:
        if self.mode is None or not self.means:
            return None, self.note or "no frequency solved"
        mean = np.array(self.means, complex)
        f = np.asarray(f, float)[:len(mean)]
        el = {r: np.asarray(v, np.int64) for r, v in (getattr(self.I.md, "elements", None) or {}).items()}
        if self.mode == "rom":
            m = self.I.ib.mesh
            V, Y = self.V_rom, self.Y_rom[:len(mean)]
            d = dict(mode="rom", p=np.asarray(m.p, float), t=np.asarray(m.t, np.int32), order=self.order, Y=Y,
                     mean=mean, f=f, elements=el, curved=is_curved(m), basis=int(V.shape[1]))
            nb = int(V.nbytes + Y.nbytes + m.p.nbytes + m.t.nbytes)   # V counted wherever it is (B-147): every
            if self.store:                                        # frequency's field reads all of it. V on disk:
                return dict(d, path=self.store, bytes=nb,         # a memmap in the window. resident: what the
                            resident=int(Y.nbytes + m.p.nbytes + m.t.nbytes),   # run holds in memory (its budget)
                            disk_bytes=int(os.path.getsize(self.store))), ""
            return dict(d, V=V, bytes=nb), ""
        if self.mode == "disk":
            self.mm.flush()
            m = self.I.ib.mesh
            del self.mm
            return dict(mode="disk", path=self.store, n=len(mean), p=np.asarray(m.p, float),
                        t=np.asarray(m.t, np.int32), order=self.order, mean=mean, f=f, elements=el, curved=is_curved(m),
                        bytes=int(m.p.nbytes + m.t.nbytes), disk_bytes=int(os.path.getsize(self.store))), ""
        if self.mode == "mesh":
            U = np.stack(self.sols)
            m = self.I.ib.mesh
            return dict(mode="mesh", p=np.asarray(m.p, float), t=np.asarray(m.t, np.int32), order=self.order, U=U,
                        mean=mean, f=f, elements=el, curved=is_curved(m),
                        bytes=int(U.nbytes + m.p.nbytes + m.t.nbytes)), ""
        Pv, G = np.stack(self.Pv), np.stack(self.G)
        return dict(mode="points", X=self.X, ok=self.ok, Pv=Pv, G=G, mean=mean, f=f,
                    bytes=int(Pv.nbytes + G.nbytes + self.X.nbytes)), ""


def _rmul(A, y):
    """A @ y for a real A and a complex y without a complex copy of A (numpy would cast A first): A y_re + j A y_im."""
    A = np.asarray(A)
    return (A @ y.real) + 1j * (A @ y.imag)


class RomU:
    """The reduced model's field as the per-frequency solution array of the other modes: U[k] = V @ Y[k] (ndof, nt)
    complex, made on demand (FemField.U). rows(k, idx) = U[k][idx] from V's rows idx only (probes, slices: a few
    rows, not the whole field per frequency); weighted(w) = w @ V once (region means: w V Y[k] per frequency)."""

    ROWS_KEPT = 4                     # V[idx] blocks kept (probe and slice point sets in turn)

    def __init__(self, V, Y):
        self.V, self.Y = V, np.asarray(Y, complex)
        self._rows = {}                                           # idx hash -> V[idx] (float64)

    def __len__(self):
        return len(self.Y)

    @property
    def shape(self):
        return (len(self.Y), int(self.V.shape[0]), int(self.Y.shape[2]))

    def _v(self):
        if self.V is None:
            raise ValueError("the FEM field was cleared")
        return self.V

    def __getitem__(self, k):
        return _rmul(self._v(), self.Y[k])

    def rows(self, k: int, idx) -> np.ndarray:
        """U[k][idx] (len(idx), nt) complex from V[idx] (read once per point set; a disk store pages in those rows)."""
        V = self._v()
        idx = np.asarray(idx, np.int64)
        h = hashlib.sha1(idx.tobytes()).hexdigest()
        Vi = self._rows.get(h)
        if Vi is None:
            if len(self._rows) >= self.ROWS_KEPT:
                self._rows.pop(next(iter(self._rows)))
            Vi = self._rows[h] = np.asarray(V[idx], float)
        return _rmul(Vi, self.Y[k])

    def weighted(self, w) -> np.ndarray:
        """w @ V (r,) for weights w (ndof,): a weighted mean of U[k] is then (w V) @ Y[k]."""
        return np.asarray(w, float) @ np.asarray(self._v())


def u_rows(U, k: int, idx) -> np.ndarray:
    """The rows idx of the field U at frequency index k, complex (len(idx), nt): RomU.rows for the reduced model (no
    whole field made), else the stored array's rows (a disk store pages in only those)."""
    if isinstance(U, RomU):
        return U.rows(k, idx)
    return np.asarray(U[k][idx]).astype(complex)


def restricted(S, G=()) -> tuple:
    """(cols, S[:, cols], [g[:, cols]]) for sparse point matrices S, G (n, ndof): the DOF columns they touch."""
    cols = np.unique(np.concatenate([S.indices] + [g.indices for g in G])) if len(G) else np.unique(S.indices)
    return cols, S[:, cols], [g[:, cols] for g in G]


class FemField:
    """A kept field (Keeper.result's dict) evaluated at points: values per frequency index k and terminal flows."""

    SNAP = 0.01                       # m: a sampled field ("points") answers within this distance of a sample

    def __init__(self, data: dict):
        self.data = data
        self.probe = None
        self._mats = {}                                           # point-set hash -> matrices
        self._rw = None                                           # region -> weights (region_means)
        self._rwV = None                                          # region -> weights @ V (a reduced-model field)
        self._rm = None                                           # region -> (mass matrix, volume) (region_rms)
        self._rmV = None                                          # region -> (V^T M V, volume) (a reduced field)
        if data.get("mode") == "disk":                            # the store opened read-only (pages on demand);
            self.U = np.load(data["path"], mmap_mode="r")         # this process deletes it at exit (or on clear)
            _STORES.add(str(data["path"]))
            _OPEN.add(self)
        elif data.get("mode") == "rom":                           # the reduced model: P(f_k) = V Y[k]
            V = data.get("V")
            if V is None:                                         # V in the disk store
                V = np.load(data["path"], mmap_mode="r")
                _STORES.add(str(data["path"]))
                _OPEN.add(self)
            self.U = RomU(V, data["Y"])
        else:
            self.U = data.get("U")

    def close(self):
        """Release a disk store's memmap (before its file is deleted); the field is unusable afterwards."""
        U = self.U
        self.U = None
        if isinstance(U, RomU):                                   # (its V: an array, or the disk store's memmap)
            V, U.V, U._rows = U.V, None, {}
            U = V
        mm = getattr(U, "_mmap", None)
        del U
        if mm is not None:
            try:
                mm.close()
            except (BufferError, ValueError):                     # still exported somewhere: freed with the array
                pass

    @property
    def nbytes(self) -> int:
        return int(self.data.get("bytes", 0))

    def get_probe(self) -> Probe:
        """The kept mesh's Probe, made once (a curved field's: MeshTet2, the isoparametric map). Only for a field kept
        on its mesh ("mesh" or "disk")."""
        if self.probe is None:
            d = self.data
            self.probe = Probe(d["p"], d["t"], d["order"], d.get("curved", False))
        return self.probe

    def _key(self, X):
        return hashlib.sha1(np.ascontiguousarray(X, float).tobytes()).hexdigest()

    def _matrices(self, X):
        h = self._key(X)
        m = self._mats.get(h)
        if m is None:
            d = self.data
            if d["mode"] in ON_MESH:
                m = self.get_probe().matrices(X)
            else:
                from scipy.spatial import cKDTree
                dist, ix = cKDTree(d["X"]).query(X)
                m = (ix, dist < self.SNAP)
            if len(self._mats) > 400:                            # (pieces x views: a few dozen)
                self._mats.clear()
            self._mats[h] = m
        return m

    def at(self, k: int, U, X):
        """(p (n,), grad p (n, 3), valid (n,)) at points X (n, 3) m for frequency index k and terminal flows U."""
        X = np.asarray(X, float).reshape(-1, 3)
        U = np.asarray(U, complex)
        d = self.data
        if d["mode"] in ON_MESH:
            V, G, ok = self._matrices(X)
            if isinstance(self.U, RomU):                          # the reduced model: only the rows the points touch
                h = ("cols", self._key(X))
                r = self._mats.get(h)
                if r is None:
                    r = self._mats[h] = restricted(V, G)
                cols, V, G = r
                u = self.U.rows(k, cols) @ U
            else:
                u = np.asarray(self.U[k]).astype(complex) @ U
            return V @ u, np.column_stack([g @ u for g in G]), ok
        ix, near = self._matrices(X)
        ok = near & d["ok"][ix]
        p = d["Pv"][k][ix].astype(complex) @ U
        g = np.stack([d["G"][k][j][ix].astype(complex) @ U for j in range(3)], axis=1)
        return p, g, ok

    def mean(self, k: int, U) -> complex:
        return complex(self.data["mean"][k] @ np.asarray(U, complex))

    def region_means(self, k: int, U, elements: dict | None = None) -> dict:
        """{space: mean pressure} at frequency index k for terminal flows U: the volume mean over each space's
        tetrahedra (elements {space: tet indices}, default the kept mesh's labels), so a chamber shows its own mean
        and not the group's. Empty for a points-only field."""
        d = self.data
        if d["mode"] not in ON_MESH:
            return {}
        el = elements if elements is not None else d.get("elements") or {}
        if self._rw is None or set(self._rw) != {r for r, v in el.items() if len(v)}:
            import skfem
            self.get_probe()
            self._rw = {}
            for r, tets in el.items():
                tets = np.asarray(tets, np.int64)
                if not len(tets):
                    continue
                b = skfem.Basis(self.probe.mesh, self.probe.elem, intorder=2, elements=tets)
                w = skfem.asm(skfem.LinearForm(lambda v, w_: v), b)
                self._rw[r] = w / max(float(w.sum()), 1e-30)
            self._rwV = None
        U = np.asarray(U, complex)
        if isinstance(self.U, RomU):                              # the reduced model: w V once per space, then
            if self._rwV is None:                                 # (w V) Y[k] per frequency (no whole field)
                self._rwV = {r: self.U.weighted(w) for r, w in self._rw.items()}
            Y = self.U.Y[k]
            return {r: complex((wV @ Y) @ U) for r, wV in self._rwV.items()}
        u = np.asarray(self.U[k]).astype(complex) @ U
        return {r: complex(w @ u) for r, w in self._rw.items()}

    def region_rms(self, k: int, U, elements: dict | None = None) -> dict:
        """{space: rms pressure} at frequency index k for terminal flows U: sqrt(u^H M u / V) with M the consistent
        mass matrix of the space's tetrahedra (the volume mean of |p|^2; never 0 unless the space is silent). The
        Deviation's reference (B-067): unlike the complex mean, it does not vanish at a cavity mode. Empty for a
        points-only field. Key None: the whole field (every space together)."""
        ms = self._region_ms(k, U, elements)
        if not ms:
            return {}
        out = {r: float(np.sqrt(m)) for r, (m, _v) in ms.items()}
        V = sum(v for _m, v in ms.values())
        out[None] = float(np.sqrt(sum(m * v for m, v in ms.values()) / max(V, 1e-30)))
        return out

    def _region_ms(self, k: int, U, elements: dict | None = None) -> dict:
        """{space: (mean |p|^2 over its volume, volume m^3)} (region_rms)."""
        d = self.data
        if d["mode"] not in ON_MESH:
            return {}
        el = elements if elements is not None else d.get("elements") or {}
        want = {r for r, v in el.items() if len(v)}
        if self._rm is None or set(self._rm) != want:
            import skfem
            self.get_probe()
            self._rm, self._rmV = {}, None
            for r, tets in el.items():
                tets = np.asarray(tets, np.int64)
                if not len(tets):
                    continue
                b = skfem.Basis(self.probe.mesh, self.probe.elem, intorder=4, elements=tets)
                M = skfem.asm(skfem.BilinearForm(lambda u, v, w_: u * v), b).tocsr()
                vol = float(np.sum(b.dx))
                self._rm[r] = (M, max(vol, 1e-30))
        U = np.asarray(U, complex)
        if isinstance(self.U, RomU):                              # the reduced model: V^T M V once per space (r x r)
            if self._rmV is None:
                V = np.asarray(self.U._v(), float)
                self._rmV = {r: (V.T @ (M @ V), vol) for r, (M, vol) in self._rm.items()}
            y = self.U.Y[k] @ U
            return {r: (max(float(np.real(np.conj(y) @ (G @ y))), 0.0) / vol, vol) for r, (G, vol) in self._rmV.items()}
        u = np.asarray(self.U[k]).astype(complex) @ U
        return {r: (max(float(np.real(np.conj(u) @ (M @ u))), 0.0) / vol, vol) for r, (M, vol) in self._rm.items()}


class FemAt:
    """One Tier 2 group's field at one result frequency: the kept field, its frequency index and the terminal flows."""

    def __init__(self, field: FemField, k: int, U, omega: float, rho: float, spaces):
        self.field, self.k, self.U, self.omega, self.rho, self.spaces = field, k, U, omega, rho, tuple(spaces)

    def values(self, X, view: str, tangent=None):
        """Complex RMS pressure (Pa) or particle velocity along `tangent` (m/s; default the direction of the points) at
        X (n, 3) m; points outside the mesh take the nearest valid point's value; None when none is valid."""
        X = np.asarray(X, float).reshape(-1, 3)
        p, g, ok = self.field.at(self.k, self.U, X)
        if not ok.any():
            return None
        if view == "pressure":
            v = p
        else:
            t = tangent if tangent is not None else _tangents(X)
            v = -(g * t).sum(axis=1) / (1j * self.omega * self.rho)
        if not ok.all():
            idx = np.arange(len(X))
            good = idx[ok]
            v = v.copy()
            bad = idx[~ok]
            k = np.searchsorted(good, bad)
            lo, hi = good[np.clip(k - 1, 0, len(good) - 1)], good[np.clip(k, 0, len(good) - 1)]
            v[~ok] = v[np.where(np.abs(bad - lo) <= np.abs(hi - bad), lo, hi)]   # the nearest valid point
        return v

    def mean(self) -> complex:
        return self.field.mean(self.k, self.U)


def _tangents(X):
    """Unit tangents of a polyline (n, 3), central differences."""
    if len(X) < 2:
        return np.tile([1.0, 0.0, 0.0], (len(X), 1))
    T = np.gradient(X, axis=0)
    n = np.linalg.norm(T, axis=1, keepdims=True)
    return T / np.where(n > 0, n, 1)


def states(model, result, i: int, fields: dict) -> tuple[dict, dict]:
    """The Tier 2 groups whose FEM the result uses at its frequency index i: ({space: FemAt}, {group: why the field
    is not there}). fields: {cache key: FemField} of this session."""
    from .tier2 import terminal_Z
    st = getattr(model, "tier2", None)
    if st is None:
        return {}, {}
    keys = getattr(model, "tier2_keys", {}) or {}
    terms_of = getattr(model, "tier2_terms", {}) or {}
    ends_of = getattr(model, "tier2_end_mass", {}) or {}
    ends_R = getattr(model, "tier2_end_R", {}) or {}
    nodes = getattr(result, "nodes", {}) or {}
    fi = float(result.f[i])
    out, missing = {}, {}
    for g, rec in st.records.items():
        if rec is None or not len(rec["f"]):
            continue
        k = int(np.argmin(np.abs(np.asarray(rec["f"], float) - fi)))
        if abs(float(rec["f"][k]) - fi) > 1e-6 * max(fi, 1.0):
            continue                                              # outside the FEM range: Tier 1 there
        fld = fields.get(keys.get(g))
        if fld is None:
            missing[g] = "not kept"
            continue
        terms = terms_of.get(g) or []
        if [t["surface"] for t in terms] != list(rec["terminals"]) or any(t["node"] not in nodes for t in terms):
            missing[g] = "terminals differ"
            continue
        kf = int(np.argmin(np.abs(fld.data["f"] - fi)))
        if abs(float(fld.data["f"][kf]) - fi) > 1e-6 * max(fi, 1.0):
            missing[g] = "not kept"
            continue
        p = np.array([complex(nodes[t["node"]][i]) for t in terms])
        try:                                           # with the series end mass the network solved (entry rule 4b)
            Y = -np.linalg.inv(terminal_Z(rec, k, terms, ends_of.get(g), ends_R.get(g)))
        except np.linalg.LinAlgError:
            continue
        U = -((Y + Y.T) / 2) @ p                                   # volume velocity out of the air per terminal
        fa = FemAt(fld, kf, U, 2 * np.pi * fi, model.air.rho, g)
        for n in g:
            out[n] = fa
    return out, missing
