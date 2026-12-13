"""Sparse direct solves of the Tier 2 FEM operator: Intel MKL PARDISO through pydiso, SciPy SuperLU as the fallback
(docs/engine/tier2_step2/parallel_gpu.md sections 3 and 6, rank 2).

The operator of one mesh is A(f) = sum_i c_i(f) A_i over fixed real symmetric matrices (K, M and the loss terms,
fem.Interior.affine_terms), so every frequency and every expansion point of the reduced model has the same sparsity.
PARDISO's ordering and symbolic factorisation (METIS nested dissection, phase 11) are therefore done once per mesh and
kind (Shifted); each frequency costs the numerical factorisation (phase 22) and the solves (phase 33).

- Lossless (fem.Interior.real): real symmetric indefinite, mtype -2 (LDL^T, Bunch-Kaufman pivoting).
- Lossy (step 3): complex symmetric, mtype 6 (A = A^T, not Hermitian).
- Only the upper triangle is passed (the pattern's union over all A_i, the values summed into it per frequency).
- MKL runs its sequential layer (MKL_THREADING_LAYER=SEQUENTIAL, set before MKL loads): one thread per solve. The
  FEM groups of a run go in parallel processes instead (tier2.worker). This also keeps MKL's OpenMP runtime
  (libiomp5) out of the processes that load gmsh (libgomp), parallel_gpu.md 3.4.
- Peak memory: PARDISO's own report after the analysis (iparm 15-17, KB): max(iparm[14], iparm[15] + iparm[16]).
- A factorisation with perturbed pivots (iparm[13] > 0: the matrix singular or nearly so, a closed-cavity mode hit
  exactly) is done again by SuperLU, which raises at an exactly singular matrix as before (fem.Interior.factor_nudged
  then nudges the frequency). A PARDISO error (memory, a failed analysis) also falls back to SuperLU for the rest of
  that mesh; the reason is kept (Shifted.note).
- SuperLU is used when pydiso or MKL cannot load (the reason: why_not()) or when SOLIDWAVES_SOLVER=superlu is set.

One live factorisation per Shifted: a new factor() invalidates the previous Factor (its solve raises). The direct sweep
and the reduced model use one factorisation at a time.
"""
from __future__ import annotations

import os
import threading
import time

import numpy as np
import scipy.sparse as sp

PARDISO = "PARDISO"
SUPERLU = "SuperLU"
FORCE_ENV = "SOLIDWAVES_SOLVER"                 # "superlu": never PARDISO (a comparison or a problem with MKL)
MKL_KERNELS = ("mkl_core", "mkl_sequential", "mkl_def", "mkl_mc3", "mkl_avx2", "mkl_avx512", "mkl_avx10") + (
    () if os.name == "nt" else ("mkl_intel_lp64",))
#                                          MKL loads these at the first solve (the kernel by the CPU) and ends the
#                                          process when one is missing ("Intel oneMKL FATAL ERROR: Cannot load ...",
#                                          measured 19.11 with the others hidden): PARDISO is used only when all lie
#                                          next to mkl_rt (the trimmed portable build, packaging/solidwaves.spec). The vector
#                                          math (mkl_vml_*) and threading layers other than sequential are not needed
MKL_DIR_ENV = "SOLIDWAVES_MKL_DIR"              # the folder the user chose (Settings > Tier 2 > Locate MKL), for every process
MKL_RT = ("mkl_rt.3", "mkl_rt.so.3")    # the runtime pydiso is built against (oneMKL 2026; pydiso 0.3.1's import table:
#                                          mkl_rt.3.dll on Windows, libmkl_rt.so.3 on Linux)
MKL_URL = "https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl-download.html"
#                                          Intel's page: SolidWaves never downloads anything itself. The user opens it in the
#                                          browser, installs MKL, and SolidWaves finds it (the user, 19.11: no network code)
_LOADED: list = []                       # [(module or None, reason)] once tried
_DLL_DIRS: list = []                     # Windows DLL folders added for MKL


def _intel_roots() -> list[str]:
    """Intel's oneAPI folders: Program Files (x86) and Program Files on Windows, /opt/intel and ~/intel on Linux."""
    if os.name == "nt":
        return [os.path.join(r, "Intel", "oneAPI") for r in
                (os.environ.get(k) for k in ("ProgramFiles(x86)", "ProgramFiles")) if r]
    return ["/opt/intel/oneapi", os.path.expanduser("~/intel/oneapi")]


def intel_start() -> str:
    """Where Locate MKL opens (B-188): Intel's install folder (Program Files (x86)\\Intel first, where Intel's installer
    puts oneAPI), else the program files folder; "" when none exists."""
    roots = [r for r in (os.environ.get(k) for k in ("ProgramFiles(x86)", "ProgramFiles")) if r]
    cands = [os.path.join(r, "Intel") for r in roots] + roots + ["/opt/intel", os.path.expanduser("~/intel")]
    return next((c for c in cands if os.path.isdir(c)), "")


_INTEL_SUBS = (("mkl", "bin"), ("mkl", "redist", "intel64"), ("mkl", "lib"), ("bin",), ("lib",))
#                                          below oneAPI: mkl/<version>/bin (Windows), mkl/<version>/redist/intel64 (older
#                                          Windows installs), mkl/<version>/lib (Linux), <version>/bin and <version>/lib
#                                          (the unified layout of oneAPI 2024 and later)


def intel_dirs() -> list[str]:
    """Where Intel's own oneMKL installer puts the runtime libraries, newest version first."""
    import glob
    out = []
    for root in _intel_roots():
        for sub in _INTEL_SUBS:
            for v in ("latest", "*"):
                parts = (sub[0], v) + sub[1:] if sub[0] == "mkl" else (v,) + sub
                for d in sorted(glob.glob(os.path.join(root, *parts)), key=_version_key, reverse=True):
                    if d not in out and os.path.isdir(d):
                        out.append(d)
    return out


def _version_key(path: str) -> tuple:
    """The version numbers in a path, to sort the newest first: '.../mkl/2026.2/bin' -> (2026, 2)."""
    import re
    return tuple(int(x) for x in re.findall(r"\d+", path))


def _wheel_dir() -> str | None:
    """The folder of the mkl wheel's runtime (a Python install with pip's mkl package), or None."""
    try:
        import importlib.metadata as md
        dist = md.distribution("mkl")
        for f in dist.files or ():
            if os.path.basename(str(f)).lower().startswith(("mkl_rt", "libmkl_rt")):
                return os.path.dirname(os.path.normpath(str(dist.locate_file(f))))
    except Exception:                                    # noqa: BLE001 - no mkl metadata (frozen, system install)
        pass
    return None


def _known_dirs() -> list[str]:
    """The folders searched without the user's choice: the portable build's, the mkl wheel's, Intel's install folders,
    the prefix's."""
    import sys
    out = []
    base = getattr(sys, "_MEIPASS", None)
    if base:
        out.append(base)
    w = _wheel_dir()
    if w:
        out.append(w)
    out += intel_dirs()
    out += [os.path.join(sys.prefix, "Library", "bin"), os.path.join(sys.prefix, "lib")]
    return out


def _mkl_dirs() -> list[str]:
    """Folders that may hold the MKL runtime libraries: the one the user chose first, then _known_dirs()."""
    chosen = os.environ.get(MKL_DIR_ENV, "").strip()
    return ([chosen] if chosen else []) + _known_dirs()


def _names(d: str) -> list[str]:
    try:
        return [n.lower() for n in os.listdir(d)]
    except OSError:
        return []


def _runtime(d: str) -> list[str]:
    """The MKL runtime files pydiso needs in folder d (mkl_rt.3.dll, libmkl_rt.so.3)."""
    import glob
    return sorted(f for n in MKL_RT for f in glob.glob(os.path.join(d, f"*{n}*")))


def _missing(names: list[str]) -> list[str]:
    """The MKL_KERNELS libraries not among the file names of one folder."""
    return [k for k in MKL_KERNELS if not any(k in n for n in names)]


def _complete(d: str) -> bool:
    """d holds oneMKL 2026's runtime and every library of MKL_KERNELS (B-136: a lone mkl_rt is not enough)."""
    names = _names(d)
    return any(r in n for n in names for r in MKL_RT) and not _missing(names)


def _partial_dir() -> str | None:
    """The first folder with an MKL runtime of any version, complete or not."""
    return next((d for d in _mkl_dirs() if any("mkl_rt" in n for n in _names(d))), None)


def mkl_dir() -> str | None:
    """The first folder with a complete oneMKL 2026 (runtime and kernels, _complete), or None. A folder with only some
    of the files is passed over: the build of 20.11 carried a lone mkl_rt.3.dll that hid a full install (B-136)."""
    return next((d for d in _mkl_dirs() if _complete(d)), None)


def find_mkl(root: str, depth: int = 6, limit: int = 20000) -> str | None:
    """A complete oneMKL 2026 in root or below it (Locate MKL accepts any parent folder, such as Intel or oneAPI, the
    user 20.11): every folder down to `depth` levels, at most `limit` folders; the newest version first, then the
    shallowest. None when none is complete."""
    from collections import deque
    found, todo, seen = [], deque([(os.path.normpath(root), 0)]), 0
    while todo and seen < limit:
        d, lev = todo.popleft()
        seen += 1
        try:
            ents = list(os.scandir(d))
        except OSError:
            continue
        names = [e.name.lower() for e in ents if not e.is_dir()]
        if any(r in n for n in names for r in MKL_RT) and not _missing(names):
            found.append(d)
        if lev < depth:
            todo += [(e.path, lev + 1) for e in ents if e.is_dir()]
    if not found:
        return None
    return max(found, key=lambda d: (_version_key(os.path.relpath(d, root)), -d.count(os.sep)))


def mkl_status() -> tuple[str, str, str]:
    """(state, folder, text) of the fast solver for Settings > Tier 2, without loading MKL: "ok" (PARDISO will run),
    "old" (an MKL without the runtime pydiso needs), "incomplete" (files missing, and no complete MKL anywhere),
    "none" (no MKL found, or no pydiso), "off" (SOLIDWAVES_SOLVER=superlu)."""
    import importlib.util
    if os.environ.get(FORCE_ENV, "").strip().lower() == "superlu":
        return "off", "", "SuperLU. The fast solver is switched off."
    try:
        has_pydiso = importlib.util.find_spec("pydiso") is not None
    except (ImportError, ValueError):
        has_pydiso = False
    d = mkl_dir() if has_pydiso else None
    if d is not None:
        return "ok", d, "PARDISO, with Intel MKL."
    p = _partial_dir() if has_pydiso else None
    if p is None:
        return "none", "", "SuperLU. Intel MKL not found. With it, PARDISO solves Tier 2 several times faster."
    if not _runtime(p):
        return "old", p, "SuperLU. The Intel MKL found is not oneMKL 2026. Install oneMKL 2026 for PARDISO."
    return "incomplete", p, f"SuperLU. Intel MKL found, but files are missing: {', '.join(_missing(_names(p)))}."


def _kernels_missing() -> list[str]:
    """The MKL libraries of MKL_KERNELS missing ([] when a complete MKL is found, or no MKL at all: the loader's own
    search then decides). Without a complete one: those missing next to the first mkl_rt found."""
    if mkl_dir() is not None:
        return []
    p = _partial_dir()
    return _missing(_names(p)) if p is not None else []


LAYER_ENV = "SOLIDWAVES_MKL_LAYER"      # "sequential": PARDISO on one thread per process (a problem with OpenMP)
THREAD_LAYER = ("INTEL", ("mkl_intel_thread", "libiomp5md")) if os.name == "nt" else ("GNU", ("mkl_gnu_thread",))
#                                          B-284: PARDISO's factorisation on several threads. Linux: MKL's GNU OpenMP
#                                          layer, the libgomp gmsh loads anyway. Windows: Intel's OpenMP. Used only when
#                                          its files lie next to mkl_rt, else the sequential layer (MKL ends the process
#                                          when a layer's library is missing)
_THREADS = {"layer": "SEQUENTIAL", "fn": None, "n": 1}


def _layer() -> str:
    """The MKL threading layer to load: THREAD_LAYER when its libraries are found, else SEQUENTIAL."""
    forced = os.environ.get(LAYER_ENV, "").strip().upper()
    if forced:
        return forced
    import sys
    dirs = [x for x in (mkl_dir(), getattr(sys, "_MEIPASS", None)) if x]
    layer, need = THREAD_LAYER
    for d in dirs:
        names = _names(d)
        if all(any(k in n for n in names) for k in need):
            return layer
    return "SEQUENTIAL"


def threads_from(fn) -> None:
    """fn() -> the threads the next factorisation may use (a FEM group process: its share of the cores, B-284)."""
    _THREADS["fn"] = fn


def set_threads(n: int | None = None) -> int:
    """PARDISO's threads for the next factorisation: n, else threads_from's count, else compute.cores. 1 on the
    sequential layer or in a process started with MKL_NUM_THREADS=1 (a direct sweep's processes)."""
    if n is None:
        n = threads_wanted()
    if _THREADS["layer"] == "SEQUENTIAL":
        return 1
    n = max(int(n), 1)
    if n != _THREADS["n"]:
        try:
            import ctypes
            rt = ctypes.CDLL("mkl_rt.3.dll" if os.name == "nt" else "libmkl_rt.so.3")
            rt.MKL_Set_Num_Threads(ctypes.c_int(n))
            _THREADS["n"] = n
        except Exception:                                # noqa: BLE001 - threads as they are
            return _THREADS["n"]
    _THREADS["seen"] = sorted(set(_THREADS.get("seen", [])) | {n})
    return n


def threads_wanted() -> int:
    """The threads the next factorisation of this process gets: threads_from's count, else compute.cores. 1 on the
    sequential layer or in a process started with MKL_NUM_THREADS=1 (a direct sweep's processes)."""
    pardiso()
    if _THREADS["layer"] == "SEQUENTIAL" or os.environ.get("MKL_NUM_THREADS") == "1":
        return 1
    from .compute import cores
    return max(int(_THREADS["fn"]() if _THREADS["fn"] is not None else cores()), 1)


def threads_seen(reset: bool = False) -> list:
    """The thread counts this process's factorisations used since the last reset."""
    out = list(_THREADS.get("seen", []))
    if reset:
        _THREADS["seen"] = []
    return out


def _load():
    """pydiso.mkl_solver with MKL's threading layer (_layer: threaded when available, B-284), proved by a 2 x 2
    indefinite solve."""
    os.environ.setdefault("MKL_THREADING_LAYER", _layer())
    os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")      # the same result on any number of threads: a sweep's
    #                                                       processes on 1 thread match its parent's (test C4), no
    #                                                       slower (91,000 points: 3.0 / 1.35 s on 1 / 3 threads)
    os.environ.setdefault("MKL_INTERFACE_LAYER", "LP64")
    _THREADS["layer"] = os.environ["MKL_THREADING_LAYER"].upper()
    _THREADS["n"] = 0                                    # (unknown: the first set_threads sets it)
    miss = _kernels_missing()
    if miss:
        raise ImportError(f"MKL files missing: {', '.join(miss)}")
    import sys
    base = getattr(sys, "_MEIPASS", None)
    if base and os.name == "nt":                         # the portable build: MKL's DLLs beside the others
        _DLL_DIRS.append(os.add_dll_directory(base))   # (kept: the handle removes the folder when closed)
    d = mkl_dir()
    if d is not None:                                    # an MKL the user installed (Intel's installer or a folder
        import ctypes                                    # chosen in Settings): its folder on the DLL path, its
        #                                                  runtime loaded first, so pydiso's import finds it
        if os.name == "nt":
            _DLL_DIRS.append(os.add_dll_directory(d))
        rt = _runtime(d)
        if rt:
            ctypes.CDLL(rt[0], mode=getattr(ctypes, "RTLD_GLOBAL", 0))
    from pydiso import mkl_solver
    A = sp.csr_matrix(np.array([[1.0, 2.0], [2.0, -1.0]]))
    x = mkl_solver.MKLPardisoSolver(A, matrix_type=-2).solve(np.array([5.0, 0.0]))
    if not np.allclose(x, [1.0, 2.0]):
        raise RuntimeError("PARDISO test solve wrong")
    return mkl_solver


_LOCK = threading.Lock()


def pardiso():
    """pydiso.mkl_solver when MKL PARDISO loads (tried once per process), else None (why_not() says why)."""
    if os.environ.get(FORCE_ENV, "").strip().lower() == "superlu":
        return None
    with _LOCK:                                          # (preload's thread may be loading it)
        if not _LOADED:
            try:
                _LOADED.append((_load(), ""))
            except Exception as ex:                      # noqa: BLE001 - any failure: SuperLU
                _LOADED.append((None, f"{type(ex).__name__}: {ex}"))
    return _LOADED[0][0]


def preload() -> None:
    """PARDISO loaded in the background of a new FEM process (6.4 s on the first load), while the process meshes or
    reads its mesh: the first solve then finds it loaded."""
    if _LOADED or os.environ.get(FORCE_ENV, "").strip().lower() == "superlu":
        return
    threading.Thread(target=pardiso, daemon=True).start()


def why_not() -> str:
    """Why PARDISO is not used ("" when it is)."""
    if os.environ.get(FORCE_ENV, "").strip().lower() == "superlu":
        return f"{FORCE_ENV}=superlu is set"
    pardiso()
    return _LOADED[0][1]


def solver_name() -> str:
    """The solver of this process: PARDISO or SuperLU."""
    return PARDISO if pardiso() is not None else SUPERLU


def expected_solver() -> str:
    """The solver a worker process will use, without loading MKL here (the window's process): PARDISO when pydiso is
    installed and its MKL files are complete (the result of an earlier load in this process wins), else SuperLU."""
    if os.environ.get(FORCE_ENV, "").strip().lower() == "superlu":
        return SUPERLU
    if _LOADED:
        return PARDISO if _LOADED[0][0] is not None else SUPERLU
    import importlib.util
    try:
        found = importlib.util.find_spec("pydiso") is not None
    except (ImportError, ValueError):
        found = False
    return PARDISO if found and not _kernels_missing() else SUPERLU


def mkl_version() -> str:
    """'2026.0.2' when PARDISO loads, else ''."""
    m = pardiso()
    if m is None:
        return ""
    try:
        v = m.get_mkl_version()
        return f"{v['MajorVersion']}.{v['MinorVersion']}.{v['UpdateVersion']}"
    except Exception:                                    # noqa: BLE001
        return ""


# ---- factorisations -------------------------------------------------------------------------------------------
class SuperLUFactor:
    """SciPy's splu of the full matrix (fem.Interior's ordering and options). solve(B, trans) as splu's; L, U."""
    solver = SUPERLU

    def __init__(self, A, real: bool):
        import scipy.sparse.linalg as spla
        A = A.tocsc()
        self.lu = spla.splu(A if real else A.astype(complex), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                            options=dict(SymmetricMode=True))
        self.real = real
        self.nnz = int(self.lu.L.nnz + self.lu.U.nnz)
        self.bytes = int(self.nnz * ((8 if real else 16) + 4))     # values and int32 row indices of L and U
        self.peak = 0                                              # (no report: tier2 estimates it)
        self.analysis = 0.0                                        # (no separate analysis)

    def solve(self, B, trans: str = "N"):
        return self.lu.solve(np.asarray(B), trans=trans)

    @property
    def L(self):
        return self.lu.L

    @property
    def U(self):
        return self.lu.U


class PardisoFactor:
    """A PARDISO factorisation of a Shifted operator: solve(B) (A symmetric: trans ignored); nnz of the factor, bytes
    (values and int32 column indices), peak (PARDISO's peak memory report, bytes). Valid until the next factor()."""
    solver = PARDISO

    def __init__(self, op: "Shifted", gen: int):
        self.op, self.gen = op, gen
        self.real = op.real
        self.nnz, self.peak = op.nnz, op.peak
        self.bytes = int(self.nnz * ((8 if self.real else 16) + 4))
        self.analysis = float(getattr(op, "last_analysis", 0.0))      # seconds of the analysis this call did (once)

    def solve(self, B, trans: str = "N"):
        if self.gen != self.op.gen:
            raise RuntimeError("PARDISO solve replaced by a later one")   # text-rule: not shown
        B = np.asarray(B)
        dt = np.float64 if self.real else np.complex128
        if self.real and np.iscomplexobj(B):
            return self.solve(B.real) + 1j * self.solve(B.imag)
        return self.op.solver.solve(np.asarray(B, dt))


class Shifted:
    """The operator sum_i c_i A_i of fixed real symmetric sparse matrices `mats` on their union pattern's upper
    triangle, factorised by PARDISO with the analysis done once (module docstring). real: float64 values (mtype -2),
    else complex128 (mtype 6). factor(coefs) -> PardisoFactor, or raises PardisoFailed (the caller uses SuperLU)."""

    def __init__(self, mats: list, real: bool):
        n = mats[0].shape[0]
        pat = None
        for A in mats:
            a = abs(sp.csr_matrix(A))
            pat = a if pat is None else pat + a
        P = sp.triu(pat, format="csr")
        P.sum_duplicates()
        P.sort_indices()
        self.n, self.real = n, bool(real)
        self.indptr = P.indptr.astype(np.int32)
        self.indices = P.indices.astype(np.int32)
        rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(P.indptr))
        key = rows * n + P.indices.astype(np.int64)                # row-major and sorted: searchsorted
        self.data = []
        for A in mats:
            T = sp.triu(sp.csr_matrix(A), format="coo")
            pos = np.searchsorted(key, T.row.astype(np.int64) * n + T.col.astype(np.int64))
            self.data.append(np.bincount(pos, weights=np.real(T.data), minlength=len(key)))
        self.solver, self.gen, self.nnz, self.peak, self.note, self.t_analysis = None, 0, 0, 0, "", 0.0
        self.mtype = -2 if self.real else 6

    def matrix(self, coefs):
        dt = np.float64 if self.real else np.complex128
        v = np.zeros(len(self.indices), dt)
        for c, d in zip(coefs, self.data):
            v += (float(np.real(c)) if self.real else complex(c)) * d
        return sp.csr_matrix((v, self.indices, self.indptr), shape=(self.n, self.n))

    def factor(self, coefs) -> PardisoFactor:
        m = pardiso()
        if m is None:
            raise PardisoFailed(why_not())
        A = self.matrix(coefs)
        self.last_analysis = 0.0
        set_threads()                                    # B-284: the cores the other FEM groups left free
        try:
            if self.solver is None:                      # phase 11 once: ordering, symbolic factorisation, memory
                t0 = time.perf_counter()
                s = m.MKLPardisoSolver(A, matrix_type=self.mtype, factor=False)
                self.t_analysis = self.last_analysis = time.perf_counter() - t0
                ip = s.iparm
                self.peak = int(max(ip[14], ip[15] + ip[16])) * 1024
                self.solver = s
            self.solver.refactor(A)                      # phase 22
            ip = self.solver.iparm
        except Exception as ex:                          # noqa: BLE001 - memory, analysis: SuperLU from now on
            self.note = f"PARDISO failed, {type(ex).__name__}: {ex}"
            self.solver = None
            raise PardisoFailed(self.note) from ex
        self.nnz = int(ip[17])
        self.gen += 1
        if int(ip[13]) > 0:                              # perturbed pivots: singular or nearly (a cavity mode)
            raise PerturbedPivots(int(ip[13]))
        return PardisoFactor(self, self.gen)


class PardisoFailed(RuntimeError):
    """PARDISO cannot factorise this operator (not loaded, out of memory, a failed analysis): SuperLU instead."""


class PerturbedPivots(ArithmeticError):
    """PARDISO perturbed pivots: this one factorisation goes to SuperLU (it raises when exactly singular)."""
