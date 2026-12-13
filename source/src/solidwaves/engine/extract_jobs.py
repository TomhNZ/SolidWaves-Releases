"""The expensive part of Tier 1 as independent jobs: line extractions and entry corrections.

Each job is keyed by the geometry it depends on (the STEP file, the region's volume and box, its surfaces, the
mesh settings), so a result can be reused:
  * across runs and variants - a cache of compact records (kept in the project file by the app);
  * across mirror images - two lines that are mirror images of each other share one extraction;
and the remaining jobs run in parallel worker processes (Gmsh keeps one model per process): a job that meshes in 3D
builds the model itself, a line's 2.5D section is meshed in the calling process on the run's own build (tier1.JobModel).

A record holds what Tier 1 needs from an extraction - the potential levels, the area and path coordinate on
them, the true volume between the levels used for the 1D profile, the potential at the tap points - not the mesh.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field

import numpy as np

SCHEMA = 3                           # bump when a record's meaning changes (old cache entries are then ignored). 3: block H, 29.11: line meshes weld nodes under 1 um and close CAD seams
_DIGESTS: dict = {}


def step_digest(path) -> str:
    """SHA-1 of the STEP file (memoised by path, size and modification time)."""
    st = os.stat(path)
    k = (str(path), st.st_size, st.st_mtime_ns)
    if k not in _DIGESTS:
        h = hashlib.sha1()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        _DIGESTS[k] = h.hexdigest()
    return _DIGESTS[k]


def _r(x, q):
    return [round(float(v) / q) * q for v in np.ravel(x)]


def region_signature(b, name: str) -> dict:
    """What a region's shape is recognised by: volume, box and its surfaces (centre, area, normal)."""
    r = b.region(name)
    caps = []
    for c in r["caps"]:
        s = b.surfaces.get(c)
        if s is not None:
            caps.append((c, _r(s["centre"], 1e-4), round(float(s["area"]) * 1e6), _r(np.abs(s["normal"]), 1e-3)))
    return dict(V=round(float(r["volume"]) * 1e7), box=_r(r["bbox"], 5e-4), caps=sorted(caps))


def _settings_part(s, kind: str) -> dict:
    if kind == "mass":                               # a chamber's static mass matrix (tier1._mass_job): its own mesh rule
        return {}
    from .tier1 import BRANCH_COST, STANDARD_SECONDS   # sized per job (tier1.line_h, section_h, entry_h). "std": the
    std = dict(std=[2, STANDARD_SECONDS, BRANCH_COST, sorted(DEFAULT_RATES.items()), SIZE_EXP])   # key of the
    #                                                  program mesh, as named when it was the "standard" quality: the
    #                                                  stored records keep their keys
    if kind == "entry":
        return dict(h=s.h_entry, o=s.entry_order, **std)
    return dict(hs=s.h_section, hv=s.h_volume, ca=s.cells_across, hm=s.h_min, o=s.order, n=s.nseg, **std)


def job_key(kind: str, digest: str, b, regions: list, args: dict, s, braces=()) -> str:
    payload = dict(v=SCHEMA, k=kind, step=digest, regions=[region_signature(b, r) for r in regions], args=args,
                   s=_settings_part(s, kind), braces=sorted(braces))
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=float).encode()).hexdigest()


# ---- records -------------------------------------------------------------------------------------------
@dataclass
class CachedExtraction:
    """The parts of a Laplace extraction (extraction.LaplaceResult) that Tier 1 uses, without the mesh."""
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
    vol_bins: np.ndarray               # true volume between the levels of the nseg-segment profile
    taps_phi: dict = field(default_factory=dict)
    how: dict = field(default_factory=dict)
    source: str = "extracted"          # "extracted", "cache" or "mirror of <line>"
    closed: bool = False               # closed-line extraction (phi = 0 on the dead end found by the flow)
    x0: float = 0.0                    # ... and the length of the dead end behind it
    centre: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))   # centreline: centre of volume per slab of
                                                                            # equal potential, a -> b (m)
    parallel: dict = field(default_factory=dict)   # paths.parallel_info: nature, share, passages per slab

    @property
    def L_eff(self) -> float:
        return self.area_a / self.Q

    def reversed(self) -> "CachedExtraction":
        """The same line seen from its other end (for a mirror image whose ends come in the other order)."""
        L = float(self.x[-1]) if len(self.x) else 0.0
        return CachedExtraction(self.dim, self.depth, self.Q, self.V, self.area_b, self.area_a, 1 - self.levels[::-1],
                                self.S[::-1].copy(), L - self.x[::-1], self.mean_path, self.V1D, list(self.branches[::-1]),
                                self.n_dofs, self.iterations, self.residual, self.vol_bins[::-1].copy(),
                                {k: 1 - v for k, v in self.taps_phi.items()}, dict(self.how), self.source, self.closed, self.x0,
                                np.asarray(self.centre)[::-1].copy(),
                                dict(self.parallel, passages=list(self.parallel.get("passages", []))[::-1]) if self.parallel else {})

    def mirrored(self, axis: int, value: float) -> "CachedExtraction":
        """The same record for the mirror image across the plane x[axis] = value (only the centreline moves)."""
        from dataclasses import replace
        c = np.array(self.centre, float)
        if len(c):
            c[:, axis] = 2 * value - c[:, axis]
        par = self.parallel
        if par and par.get("r1") and par.get("dim", 3) == 3:   # R1's fork points and paths move with it

            def mp(q):
                q = np.array(q, float).reshape(-1, 3)
                q[:, axis] = 2 * value - q[:, axis]
                return q.tolist()
            par = dict(par, r1=[dict(f, pt=mp(f["pt"])[0], paths=[mp(p_) for p_ in f["paths"]],
                                     planes=[[k, 2 * value - c_ if k == axis else c_] for k, c_ in f["planes"]])
                                for f in par["r1"]])
        return replace(self, centre=c, parallel=par)


_ARRAYS = ("levels", "S", "x", "vol_bins", "centre")


CENTRE_SUB = 3                       # sample steps per cell edge for the slab centroids (centre_line: 20 points per
                                     # tetrahedron)


def _simplex_samples(dim: int, sub: int) -> np.ndarray:
    """Barycentric weights (ns, dim + 1) of points spread evenly inside a simplex (a grid of sub steps per edge,
    offset into the cell): a cell's share of each slab, the potential being linear in the cell."""
    pts = []

    def rec(prefix, left):
        if len(prefix) == dim:
            pts.append(prefix + [left])
            return
        for i in range(left + 1):
            rec(prefix + [i], left - i)
    rec([], sub)
    B = np.asarray(pts, float) + 1.0 / (dim + 1)
    return B / B.sum(axis=1, keepdims=True)


def _cell_measures(P, T) -> np.ndarray:
    """Area (2D) or volume (3D) of each cell."""
    X = P[:, T]
    if P.shape[0] == 2:
        return 0.5 * np.abs((X[0, 1] - X[0, 0]) * (X[1, 2] - X[1, 0]) - (X[0, 2] - X[0, 0]) * (X[1, 1] - X[1, 0]))
    return np.abs(np.einsum("ij,ij->j", X[:, 1] - X[:, 0], np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0], axis=0))) / 6


def centre_line(res, how: dict, nb: int = 40, sub: int = CENTRE_SUB, chunk: int = 100_000) -> np.ndarray:
    """The centre of volume of up to nb slabs of equal length along the line (m, (<= nb, 3)); a 2.5D section is
    placed at the middle of its span. A slab is the air between two levels of the path coordinate x(phi) (the
    co-area distance, res.levels / res.x), each cell split by sample points (phi linear in it), and at least one
    mean cell size thick (a thinner slab follows the discretisation error of the iso-surfaces, not the air).
    Before (B-040): cells by their mean phi in 40 equal steps of phi; on FINAL's 20 mm coarse mesh a slab was a
    ragged set of cells and the centroids jumped from side to side (10 zigzags along the mid chamber)."""
    P, T, phi = res.mesh.p, res.mesh.t, np.asarray(res.phi, float)
    dim = P.shape[0]
    phi = phi[:P.shape[1]]                               # (vertex values)
    lv, xl = np.asarray(getattr(res, "levels", []), float), np.asarray(getattr(res, "x", []), float)
    xmap = (lambda v: np.interp(v, lv, xl)) if len(lv) >= 2 and len(lv) == len(xl) and xl[-1] > xl[0] else None
    w_all = _cell_measures(P, T)
    lo, hi = (float(xmap(np.min(phi))), float(xmap(np.max(phi)))) if xmap else (float(np.min(phi)), float(np.max(phi)))
    span = max(hi - lo, 1e-12)
    if xmap is not None and len(w_all):                  # mean cell size: a regular tetrahedron's (triangle's) edge
        m = float(w_all.mean())
        h = (6 * np.sqrt(2) * m) ** (1 / 3) if dim == 3 else np.sqrt(4 / np.sqrt(3) * m)
        nb = int(np.clip(round(span / max(h, 1e-9)), min(12, nb), nb))
    B = _simplex_samples(dim, max(int(sub), 1))          # (ns, dim + 1)
    vol = np.zeros(nb)
    acc = np.zeros((dim, nb))
    for a in range(0, T.shape[1], chunk):
        Tc = T[:, a:a + chunk]
        X = P[:, Tc]                                     # (dim, dim + 1, nc)
        v = B @ phi[Tc]                                  # (ns, nc): phi at the sample points
        xs = xmap(v) if xmap else v
        k = np.clip(((xs - lo) / span * nb).astype(int), 0, nb - 1).ravel()
        ws = np.broadcast_to(w_all[a:a + chunk] / len(B), xs.shape).ravel()
        vol += np.bincount(k, weights=ws, minlength=nb)
        for i in range(dim):
            acc[i] += np.bincount(k, weights=ws * np.einsum("sv,ve->se", B, X[i]).ravel(), minlength=nb)
    c = acc / np.maximum(vol, 1e-30)
    c = c[:, vol > 0].T
    if P.shape[0] == 2:
        ax = int(getattr(res, "axis", 2))
        span = (how or {}).get("span") or (0.0, 0.0)
        full = np.zeros((len(c), 3))
        full[:, [i for i in range(3) if i != ax]] = c
        full[:, ax] = (span[0] + span[1]) / 2 * 1e-3
        c = full
    return c


def record_from_result(res, nseg: int, taps_phi: dict, how: dict) -> CachedExtraction:
    from .extraction import true_volume_bins
    vb = true_volume_bins(res, np.linspace(0, 1, nseg + 1))
    return CachedExtraction(res.dim, float(res.depth), float(res.Q), float(res.V), float(res.area_a), float(res.area_b),
                            np.asarray(res.levels, float), np.asarray(res.S, float), np.asarray(res.x, float),
                            float(res.mean_path), float(res.V1D), [int(x) for x in res.branches], int(res.n_dofs),
                            int(res.iterations), float(res.residual), vb, dict(taps_phi), _jsonable(how),
                            closed=bool(getattr(res, "closed", False)), x0=float(getattr(res, "x0", 0.0)),
                            centre=centre_line(res, how), parallel=_parallel(res))


def _parallel(res) -> dict:
    """paths.parallel_info on the extraction's own mesh and potential (only where its levels are in pieces)."""
    if max(res.branches or [1]) <= 1:
        return dict(nature="single path", share=0.0, passages=[])
    try:
        from .paths import parallel_info
        return parallel_info(res.mesh, np.asarray(res.phi, float))
    except Exception:                                    # noqa: BLE001 - the old branch check then decides
        return {}


def _jsonable(d):
    return json.loads(json.dumps(d, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def to_store(cache: dict) -> tuple[dict, dict]:
    """A cache {key: record} as (json index, arrays) for saving without pickle."""
    index, arrays = {}, {}
    for k, rec in cache.items():
        if isinstance(rec, CachedExtraction):
            meta = {f: getattr(rec, f) for f in rec.__dataclass_fields__ if f not in _ARRAYS}
            meta["source"] = "cache"
            index[k] = dict(kind="line", **_jsonable(meta))
            for f in _ARRAYS:
                arrays[f"{k}.{f}"] = np.asarray(getattr(rec, f), float)
        elif isinstance(rec, dict) and rec.get("kind") in ("entry", "branch", "mass"):
            index[k] = dict(rec)
    return index, arrays


def from_store(index: dict, arrays) -> dict:
    out = {}
    for k, meta in index.items():
        try:
            if meta.get("kind") == "line":
                m = {f: v for f, v in meta.items() if f != "kind"}
                out[k] = CachedExtraction(**m, **{f: np.asarray(arrays[f"{k}.{f}"]) for f in _ARRAYS
                                                  if f"{k}.{f}" in arrays})      # older records: no centreline
            elif meta.get("kind") in ("entry", "branch", "mass"):
                out[k] = dict(meta)
        except Exception:                                # noqa: BLE001 - a damaged entry is simply re-extracted
            continue
    return out


# ---- mirror images -------------------------------------------------------------------------------------
VOLUME_TOL = 2e-3                    # mirror images: volumes within 0.2 % (a model is rarely exactly symmetric)


def mirror_maps(b, names: list, tol: float = 0.005) -> list[dict]:
    """Mirror planes x[k] = c relating pairs of the given regions (equal volume, mirrored box and surfaces), with
    the map of every region and surface they carry onto its image: [dict(axis, value, map)]."""
    regs = [b.region(n) for n in names]
    planes = set()
    for i, r1 in enumerate(regs):
        for r2 in regs[i + 1:]:
            if abs(r1["volume"] - r2["volume"]) > VOLUME_TOL * max(r1["volume"], r2["volume"]):
                continue
            b1, b2 = np.asarray(r1["bbox"]), np.asarray(r2["bbox"])
            for k in range(3):
                c = (b1[k] + b1[k + 3] + b2[k] + b2[k + 3]) / 4
                m = b1.copy()
                m[k], m[k + 3] = 2 * c - b1[k + 3], 2 * c - b1[k]
                if np.all(np.abs(m - b2) < tol) and abs(b1[k] - b2[k]) > tol:
                    planes.add((k, round(c / tol) * tol))
    out = []
    for k, c in sorted(planes):
        def mirror(p, k=k, c=c):
            q = np.array(p, float)
            q[k] = 2 * c - q[k]
            return q
        mp = {}
        for n, s in b.surfaces.items():                  # surfaces: mirrored centre, same area
            q = mirror(s["centre"])
            for n2, s2 in b.surfaces.items():
                if abs(s2["area"] - s["area"]) < 1e-3 * s["area"] + 1e-8 and np.linalg.norm(np.asarray(s2["centre"]) - q) < tol:
                    mp[n] = n2
                    break
        for r in b.regions:                              # regions: same volume, mirrored box, mirrored surfaces
            bx = np.asarray(r["bbox"], float).copy()
            bx[k], bx[k + 3] = 2 * c - bx[k + 3], 2 * c - bx[k]
            for r2 in b.regions:
                if abs(r2["volume"] - r["volume"]) <= VOLUME_TOL * r["volume"] + 1e-9 and \
                        np.all(np.abs(np.asarray(r2["bbox"]) - bx) < tol) and \
                        sorted(mp.get(x, "?") for x in r["caps"]) == sorted(r2["caps"]):
                    mp[r["name"]] = r2["name"]
                    break
        out.append(dict(axis=k, value=c, map=mp))
    return out


# ---- estimates -----------------------------------------------------------------------------------------
BYTES_PER_CELL = 7e3                 # measured: a 96 L folded line at 10 mm, P2, about 4.3 GB for 0.58 M cells
PARALLEL_FROM = 1.5e6                # total estimated cells from which extraction runs in parallel
PROCESS_START = 3.0                  # s to start the worker processes (spawn, imports); Windows is the slower one
WORKER_MEMORY = 0.5e9                # bytes per worker process besides its mesh (Gmsh, the imported STEP)


def cells_estimate(volume: float, h: float) -> float:
    """Tetrahedra in a volume meshed at size h (about 6 per cube of side h)."""
    return 6.0 * volume / h ** 3


def available_memory() -> float:
    """Free memory [bytes] (best effort; 4 GB if unknown)."""
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        ms = MS()
        ms.dwLength = ctypes.sizeof(MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):   # type: ignore[attr-defined]
            return float(ms.ullAvailPhys)
    except Exception:                                    # noqa: BLE001
        pass
    return 4e9


def total_memory() -> float:
    """Installed memory [bytes] (best effort; 8 GB if unknown)."""
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return float(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        ms = MS()
        ms.dwLength = ctypes.sizeof(MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):   # type: ignore[attr-defined]
            return float(ms.ullTotalPhys)
    except Exception:                                    # noqa: BLE001
        pass
    return 8e9


class _PMC:
    """PROCESS_MEMORY_COUNTERS (psapi.h), made on first use: ctypes.wintypes is Windows' own."""
    cls = None

    @classmethod
    def get(cls):
        if cls.cls is None:
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            cls.cls = PMC
        return cls.cls


def win_memory_api(kernel32, psapi=None):
    """B-366: GetCurrentProcess and (K32)GetProcessMemoryInfo with their C types declared. Without them ctypes passes
    the process handle as a 32-bit int: on 64-bit Windows the pseudo-handle -1 arrives cut to 0xFFFFFFFF, the call
    fails and every Tier 2 record of the VM read peak_memory 0. kernel32's K32GetProcessMemoryInfo (Windows 7 on) first,
    psapi's as the fallback. Returns (GetCurrentProcess, GetProcessMemoryInfo, PMC)."""
    import ctypes
    from ctypes import wintypes
    pmc = _PMC.get()
    cur = kernel32.GetCurrentProcess
    cur.restype = wintypes.HANDLE
    cur.argtypes = []
    info = getattr(kernel32, "K32GetProcessMemoryInfo", None)
    if info is None and psapi is not None:
        info = psapi.GetProcessMemoryInfo
    if info is None:
        raise OSError("GetProcessMemoryInfo not found")
    info.restype = wintypes.BOOL
    info.argtypes = [wintypes.HANDLE, ctypes.POINTER(pmc), wintypes.DWORD]
    return cur, info, pmc


_WIN_API = []


def _win_memory():
    """Windows: (working set, peak working set) of this process [bytes], or None (win_memory_api: typed calls)."""
    try:
        import ctypes
        if not _WIN_API:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)     # type: ignore[attr-defined]
            try:
                ps = ctypes.WinDLL("psapi", use_last_error=True)     # type: ignore[attr-defined]
            except OSError:
                ps = None
            _WIN_API.append(win_memory_api(k32, ps))
        cur, info, PMC = _WIN_API[0]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        if info(cur(), ctypes.byref(pmc), pmc.cb):
            return float(pmc.WorkingSetSize), float(pmc.PeakWorkingSetSize)
    except Exception:                                    # noqa: BLE001
        pass
    return None


def _proc_status(field: str) -> float:
    """Linux: a kB field of /proc/self/status [bytes], 0 if unknown."""
    try:
        with open("/proc/self/status", encoding="ascii") as fh:
            for line in fh:
                if line.startswith(field + ":"):
                    return float(line.split()[1]) * 1024
    except Exception:                                    # noqa: BLE001
        pass
    return 0.0


def rss_memory() -> float:
    """Memory this process holds now [bytes] (0 if unknown)."""
    if sys.platform.startswith("linux"):
        return _proc_status("VmRSS")
    w = _win_memory() if sys.platform == "win32" else None
    return w[0] if w else 0.0


def peak_memory() -> float:
    """Peak memory of this process so far [bytes] (0 if unknown). Linux: VmHWM, the process's own. ru_maxrss also
    carries the peak of the process that started it (B-345)."""
    if sys.platform.startswith("linux"):
        return _proc_status("VmHWM")
    if sys.platform == "win32":
        w = _win_memory()
        return w[1] if w else 0.0
    try:
        import resource
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)   # macOS: bytes
    except Exception:                                    # noqa: BLE001
        return 0.0


class JobMemory:
    """B-345: the memory one job adds to the process it runs in, as a job process would hold it: PROCESS_MEMORY plus
    the job's rise over the memory held at its start. A job run in the app's own process read the app's peak before.
    The rise is the process's new peak when the job set one, else the highest of samples every SAMPLE_S."""
    SAMPLE_S = 0.1

    def __init__(self):
        self.rss0, self.peak0, self.top = rss_memory(), peak_memory(), 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def _sample(self):
        while not self._stop.wait(self.SAMPLE_S):
            self.top = max(self.top, rss_memory())

    def stop(self) -> float:
        """The job's memory [bytes], 0 if this platform gives none."""
        self._stop.set()
        self._thread.join(1.0)
        self.top = max(self.top, rss_memory())
        peak1 = peak_memory()
        top = peak1 if peak1 > self.peak0 else self.top
        if self.rss0 <= 0 or top <= 0:
            return 0.0
        return PROCESS_MEMORY + max(top - self.rss0, 0.0)


def worker_count(jobs_cells: list, requested: int = 0, overhead: float = 0.0, seconds: list | None = None) -> int:
    """Parallel workers: one per core of compute.cores (all less a reserve), as many as there are jobs, and as many as fit in free memory. Small jobs run
    in one process unless the time the other processes save outweighs starting them (PROCESS_START). seconds: each
    job's estimated time, the saving is the jobs' total less the longest process's share. Without: each job's fixed
    cost `overhead` saved on the other processes (s per job: the meshing set-up, and the air built again for a job
    that opens the STEP itself, B-105). With the job builds lean (tier1.LEAN_JOB_BUILD), the large model's three lines, 3-14 s each,
    ran in one process by the overhead alone."""
    n = len(jobs_cells)
    if n <= 1:
        return 1
    from .compute import cores as run_cores
    from .compute import memory_budget
    cores = os.cpu_count() or 1
    want = run_cores(requested)
    big = sorted(jobs_cells, reverse=True)
    mem = memory_budget()
    fit, used = 0, 0.0
    for c in big:
        need = c * BYTES_PER_CELL + WORKER_MEMORY
        if used + need > mem and fit > 0:
            break
        used += need
        fit += 1
    w = max(1, min(want, n, cores, fit))
    if requested <= 0 and sum(jobs_cells) < PARALLEL_FROM:
        if seconds is not None:
            saved = float(sum(seconds)) - lanes(seconds, w)
        else:
            saved = (n - -(-n // w)) * overhead           # the jobs that no longer wait for the others' opening
        if w <= 1 or saved <= PROCESS_START:
            return 1                                     # starting processes costs more than it saves
    return w


def lanes(seconds: list, w: int) -> float:
    """The longest of w processes' shares of jobs of the given times, each job to the least loaded process, the
    longest first."""
    load = [0.0] * max(int(w), 1)
    for sec in sorted(seconds, reverse=True):
        i = int(np.argmin(load))
        load[i] += sec
    return float(max(load))


def job_seconds(kind: str, cells: float, rates: dict | None = None) -> float:
    """A job's estimated time: the meshing set-up and its cells at the rate of its kind (measured, else default).
    B-355: a chamber's mass job ("mass", LATER_RATES) at its own rate, quoted at REF_CELLS (size_factor). Before, the
    entry rate sized it at about 2 s, and the run kept Skhorn's two mass jobs of 14.4 and 15.9 s in one process."""
    if kind == "mass":
        r = float((rates or {}).get(kind, {}).get("rate", LATER_RATES[kind]))
        return JOB_OVERHEAD + cells / r * size_factor(cells)
    k = kind if kind in DEFAULT_RATES else "line3d"
    return JOB_OVERHEAD + cells / float((rates or {}).get(k, {}).get("rate", DEFAULT_RATES[k]))


# ---- running jobs ---------------------------------------------------------------------------------------
def _parent_alive(ppid: int) -> bool:
    """Whether the process that started this worker still runs. POSIX: a worker whose parent is gone is
    re-parented; Windows keeps the old parent id, so the process itself is asked (OpenProcess + wait)."""
    if os.name != "nt":
        return os.getppid() == ppid
    import ctypes
    k32 = ctypes.windll.kernel32                         # type: ignore[attr-defined]
    h = k32.OpenProcess(0x00100000, False, ppid)         # SYNCHRONIZE
    if not h:
        return False
    try:
        return k32.WaitForSingleObject(h, 0) == 0x102    # WAIT_TIMEOUT: still running
    finally:
        k32.CloseHandle(h)


_QUEUE = None                        # in a worker process: where a job's progress goes (read by the parent)
_FORWARD = None                      # in the calling process: callable(label, text) for a job's progress


def _worker_init(ppid: int, q=None, threads: int = 0):
    """In a worker: exit when the process that started it is gone (a stopped Tier 1 run); progress to q. threads > 0:
    PARDISO's threads in this worker (the run's cores over the workers, compute.cores)."""
    global _QUEUE
    _QUEUE = q
    if threads > 0:
        from .sparse_solve import threads_from
        threads_from(lambda: int(threads))

    def loop():
        while True:
            time.sleep(1.0)
            if not _parent_alive(ppid):
                os._exit(0)
    threading.Thread(target=loop, daemon=True).start()


def _timed(fn, *args, label="", before=None):
    """Run one job with its progress passed on; returns (result, seconds). The phases it reported, with the time
    each took, go into a line record's `how["phases"]` (the log lists them). before: (phases, seconds) of the job's
    part made in the calling process, its mesh (_prepared): counted first."""
    from . import extraction
    t0 = time.time()
    marks = []

    def rec(text):
        marks.append((text, time.time() - t0))
        if _QUEUE is not None:
            _QUEUE.put((label, text))
        elif _FORWARD is not None:
            _FORWARD(label, text)
    extraction.PHASE = rec
    mem = JobMemory()
    try:
        out = fn(*args)
    finally:
        extraction.PHASE = None
        job_memory = mem.stop()
        extraction.release()                             # (the job's matrices and multigrid set-up)
    total = time.time() - t0
    phases = _phases(marks, total)
    if before is not None:
        phases, total = before[0] + phases, before[1] + total
    if isinstance(out, CachedExtraction):
        out.how["phases"] = phases
        out.how["peak_memory"] = job_memory
    elif isinstance(out, dict):
        out["phases"] = phases
        out["peak_memory"] = job_memory
    return out, total


def _phases(marks, total):
    return [[txt, round((marks[i + 1][1] if i + 1 < len(marks) else total) - t, 2)] for i, (txt, t) in enumerate(marks)]


def _prepared(prep, label: str, phase=None):
    """The part of a job that needs the open model, its mesh, made in this process: (result, (phases, seconds))."""
    from . import extraction
    t0 = time.time()
    marks = []

    def rec(text):
        marks.append((text, time.time() - t0))
        if phase is not None:
            phase(label, text)
    extraction.PHASE = rec
    try:
        out = prep()
    finally:
        extraction.PHASE = None
    total = time.time() - t0
    return out, (_phases(marks, total), total)


def _warm():
    """A worker's imports, done while the calling process makes the first meshes."""
    from . import tier1  # noqa: F401


def run_jobs(jobs: list, workers: int, done=None, seconds: dict | None = None, phase=None) -> dict:
    """Run jobs [(key, fn, args, label)] or [(key, fn, args, label, prep)]; returns {key: result}. `done(label, k, n)`
    after each one; `seconds` receives each job's run time {key: s}; `phase(label, text)` reports progress inside a
    job (meshing, solving). A job with prep: prep() runs in this process, one job after the other (its mesh on the
    run's open model), and fn(prep(), *args) on its result. With more than one worker fn runs in spawned processes,
    each job sent as soon as its mesh is made; a failing job raises its error here."""
    global _FORWARD
    out = {}
    secs = seconds if seconds is not None else {}

    def ready(job):
        """fn, its arguments and the part made here (or None)."""
        key, fn, args, label, *prep = job
        if not prep:
            return fn, tuple(args), None
        res, before = _prepared(prep[0], label, phase)
        return fn, (res,) + tuple(args), before

    def here(rest):
        global _FORWARD
        _FORWARD = phase
        try:
            for job in rest:
                fn, args, before = ready(job)
                out[job[0]], secs[job[0]] = _timed(fn, *args, label=job[3], before=before)
                if done:
                    done(job[3], len(out), len(jobs))
        finally:
            _FORWARD = None
    if workers <= 1 or len(jobs) <= 1:
        here(jobs)
        return out
    import multiprocessing as mp
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    from concurrent.futures.process import BrokenProcessPool
    ctx = mp.get_context("spawn")
    q = ctx.Queue() if phase else None
    stop = threading.Event()

    def pump():                                          # the workers' progress, passed on in this process
        import queue as _q
        while not stop.is_set():
            try:
                label, text = q.get(timeout=0.2)
            except _q.Empty:
                continue
            except (EOFError, OSError):
                return
            phase(label, text)
    th = threading.Thread(target=pump, daemon=True) if q is not None else None
    if th:
        th.start()
    futs = {}

    def collect(block: bool):
        if not futs:
            return
        fin, _ = wait(list(futs), timeout=None if block else 0, return_when=FIRST_COMPLETED)
        for fu in fin:
            key, label = futs.pop(fu)
            out[key], secs[key] = fu.result()
            if done:
                done(label, len(out), len(jobs))
    try:
        from .compute import cores as run_cores
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_worker_init,
                                 initargs=(os.getpid(), q, max(run_cores() // max(workers, 1), 1))) as ex:
            if any(len(j) > 4 for j in jobs):            # the workers start while the first mesh is made here
                for _ in range(min(workers, len(jobs))):
                    ex.submit(_warm)
            for job in jobs:
                fn, args, before = ready(job)
                futs[ex.submit(_timed, fn, *args, label=job[3], before=before)] = (job[0], job[3])
                collect(False)
            while futs:
                collect(True)
    except BrokenProcessPool:
        # the worker processes could not start (a script without an `if __name__ == "__main__":` guard) or died
        # (out of memory): the jobs left run here, one after the other
        rest = [j for j in jobs if j[0] not in out]
        if done:
            done(f"parallel workers failed, {len(rest)} job{'s' if len(rest) != 1 else ''} left to run one after "
                 "the other", len(out), len(jobs))
        here(rest)
    finally:
        stop.set()
        if th:
            th.join(timeout=1.0)
    return out


# ---- run time on this machine ----------------------------------------------------------------------------
# Rates in estimated cells (`cells_estimate`) per second, per kind of job, before any run on this machine: from
# runs on a 6-core desktop (Ryzen 5 9600X, 2026-10-23). Each run then records its jobs; the estimate uses the
# median of the last ones measured on the machine.
DEFAULT_RATES = {"line3d": 13500.0, "section": 15000.0, "entry": 60000.0}
FIRST_RATES = {"line3d": 8000.0, "section": 18800.0, "entry": 32000.0}   # B-332: the estimate's rates before a first
#                                      run on this computer, the VM's (Windows, 32 logical cores; 5.12 and 8.12, the
#                                      medians of 2, 12 and 7 jobs). The run's own DEFAULT_RATES size the meshes and are
#                                      in the job keys, so they stay. Before, the estimate took DEFAULT_RATES: Skhorn's
#                                      lines and entries at 1.7 and 1.9 times the VM's speed
DEFAULT_MEMORY = {"line3d": BYTES_PER_CELL, "section": 2500.0, "entry": 2500.0}   # peak bytes per estimated cell
JOB_OVERHEAD = 1.5                   # s per job (meshing set-up) besides opening the STEP
RUN_OVERHEAD = 3.0                   # s per run besides the jobs (geometry build, network), until measured
OPEN_PER_BUILD = 0.8                 # a job's STEP opening (import, air, surfaces) against the window's build
#                                      seconds (B-105: Ported_horn 1.6-2.0 s at 2.2 s, Nine_driver_line 1.7 at 2.1, TH_box
#                                      0.6 at 0.8)
RUN_PER_OPEN = 1.3                   # a run's time besides the jobs against the run's own build, until measured (B-332,
#                                      VM 5.12: median of 11 runs 1.3, 1.0-2.5. 3.0 before, against 0.8 of the build)
LATER_RATES = {"branch": 3200.0, "mass": 1360.0}  # B-332: the jobs that run after the lines, their own kinds.
#                                      branch: a junction's flow in 3D, FIRST_RATES' line3d over tier1.BRANCH_COST (its
#                                      cells counted at that cost, tier1.job_size). mass: a chamber's air masses, cells
#                                      job_cells("entry", V, h): the VM 8.12, Skhorn's two chambers 8.6 and 10.4 s at
#                                      18,000 cells (their P2 mesh is refined at the pistons and port rims, about
#                                      140,000 mesh points; 5.12: 14.4 and 15.9 s, rate 790). B-355: the run sizes its
#                                      mass jobs by it too (job_seconds)
NEAR_FACE_S = 2.5                    # B-332: s per driver face's near-field solve on a line's mesh, until measured (VM
#                                      5.12: 2.1-3.8 s per face, a 3D horn and a 2.5D section alike; 8.12: 2.2 and 2.9)
START_S = 0.6                        # B-332: the estimate's start of a job phase's processes until measured (VM 8.12:
#                                      0.37 s for 7 processes, 0.74 s for 3); PROCESS_START stays the run's own rule
KEEP_SAMPLES = 15
SIZE_EXP = 1.3                       # a job's time ~ cells^SIZE_EXP across mesh sizes (B-132, B-206 size_factor):
#                                      TH_box, one process, 4 cores: 67.8 k cells 5.0 s, 542 k cells 71.6 s net, 1.28


def job_cells(kind: str, volume: float, h: float, height: float | None = None) -> float:
    """The estimated size of a job, as the estimate and the timing records count it: tetrahedra for a 3D line or
    an entry correction, triangles for a 2.5D section (its area volume / height over h^2, twice)."""
    if kind == "section":
        return 2.0 * volume / max(height or 0.1, 1e-3) / h ** 2
    if kind == "line2d":                                 # older records: 2 % of the 3D cells
        return cells_estimate(volume, h) * 0.02
    if kind == "entry":
        return cells_estimate(volume, h) * 3
    return cells_estimate(volume, h)


REF_CELLS = 1e5                      # the size a rate is quoted at: a job of c cells takes c / rate * size_factor(c)
PROCESS_MEMORY = 0.3e9               # bytes of a job process besides its mesh (B-205: taken off a record's peak)
MEMORY_MIN_CELLS = 5e4               # records below this size give no memory per cell (their peak is the process)


def size_factor(cells: float) -> float:
    """B-206: a job's time grows faster than its cells (time ~ cells^SIZE_EXP): its seconds over cells / rate, with the
    rate quoted at REF_CELLS. A rate measured on small jobs no longer gives a large job a fraction of its time."""
    return (max(float(cells), 1.0) / REF_CELLS) ** (SIZE_EXP - 1.0)


def _rate(sm: list) -> list:
    """Each record's rate at REF_CELLS: its cells over its seconds less the job's set-up (JOB_OVERHEAD)."""
    return [x["cells"] / max(x["seconds"] - JOB_OVERHEAD, 0.2) * size_factor(x["cells"]) for x in sm]


def load_rates(path) -> dict:
    """{kind: dict(rate, n)}: the median rate of the jobs recorded on this machine, each quoted at REF_CELLS
    (size_factor), or the default (n = 0). Every record counts at its own size, whatever its mesh (B-206: the rate
    no longer drifts with the size of other models' jobs; an old record's quality is not read). Memory per cell (B-205): the peak
    less PROCESS_MEMORY, from records of MEMORY_MIN_CELLS and more. B-332: the later phases' kinds (LATER_RATES), the
    near-field solves per driver face ("near": seconds per face) and a job phase's process start ("start"); a file
    without them gives their defaults."""
    data = {}
    try:
        data = json.loads(open(path, encoding="utf-8").read()) if path and os.path.exists(path) else {}
    except Exception:                                    # noqa: BLE001 - a damaged file: start again
        data = {}
    if not isinstance(data, dict):
        data = {}

    def valid(k):
        return [x for x in data.get(k, []) if isinstance(x, dict) and x.get("seconds", 0) > 0 and x.get("cells", 0) > 0]
    out = {}
    for k, r0 in FIRST_RATES.items():
        sm = valid(k)
        net = [x for x in sm if x.get("net")]            # B-105: a job's seconds without its STEP opening
        sm = net or sm                                   # (older records include it: no opening added then)
        rates = _rate(sm)
        mem = [max(x["memory"] - PROCESS_MEMORY, 0.0) / x["cells"] for x in sm
               if x.get("memory", 0) > 0 and x["cells"] >= MEMORY_MIN_CELLS]
        out[k] = dict(rate=float(np.median(rates)) if rates else r0, n=len(rates), net=bool(net) or not sm,
                      memory=float(np.median(mem)) if mem else DEFAULT_MEMORY[k], n_memory=len(mem), scaled=False)
    for k, r0 in LATER_RATES.items():
        rates = _rate(valid(k))
        out[k] = dict(rate=float(np.median(rates)) if rates else r0, n=len(rates))
    near = [x["seconds"] / x["cells"] for x in valid("near")]   # cells: the driver faces solved
    out["near"] = dict(seconds=float(np.median(near)) if near else NEAR_FACE_S, n=len(near))
    st = [x["seconds"] for x in data.get("start", []) if isinstance(x, dict) and x.get("seconds", -1) >= 0]
    out["start"] = dict(seconds=float(np.median(st)) if st else START_S, n=len(st))   # a phase's wall less its
    #                                                  longest job, on more than one process
    ov = [x["seconds"] for x in data.get("run", []) if x.get("seconds", -1) >= 0]   # geometry build, network: per run
    out["run"] = dict(seconds=float(np.median(ov)) if ov else RUN_OVERHEAD, n=len(ov))
    rs = [x["seconds"] / x["cells"] for x in data.get("overhead", []) if x.get("seconds", 0) > 0 and x.get("cells", 0) > 0]
    out["overhead"] = dict(ratio=float(np.median(rs)) if rs else RUN_PER_OPEN, n=len(rs))   # run / its build (B-105)
    return out


def record_timings(path, samples: list) -> None:
    """Add a run's jobs [dict(kind, cells, seconds)] to the machine's timing file (newest KEEP_SAMPLES kept)."""
    if not path or not samples:
        return
    try:
        data = json.loads(open(path, encoding="utf-8").read()) if os.path.exists(path) else {}
    except Exception:                                    # noqa: BLE001
        data = {}
    for x in samples:
        lst = data.setdefault(x["kind"], [])
        lst.append(dict(cells=float(x["cells"]), seconds=float(x["seconds"]), when=time.strftime("%Y-%m-%d %H:%M"),
                        **({"memory": float(x["memory"])} if x.get("memory") else {}),
                        **({"net": True} if x.get("net") else {})))
        data[x["kind"]] = lst[-KEEP_SAMPLES:]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
