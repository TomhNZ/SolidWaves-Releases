"""A direct FEM sweep's frequencies over several processes (block 3, 20.11).

The user, VM 20.11: FINAL, Tier 2 direct, 10-1799 Hz, 300 frequencies, 52,109 mesh points: 172 s on 2 of 16 cores
("Pardiso not solving on all cores"). Each FEM group ran in one process with one thread (MKL's sequential layer), and a
direct sweep solves its frequencies one after the other. The frequencies are independent: each is one factorisation and
one solve of A(f) = K - s M + sum theta_j(f) A_j.

How it goes:
- The parent assembles the operator once (fem.Interior) and solves the first frequency itself: that measures the time
  per frequency and the factor's memory on this computer.
- Frozen: the operator's matrices, its coefficients at every frequency of the sweep (and at f (1 + NUDGE) for an exact
  cavity mode), the terminals. No closures: it pickles, and each process builds its own PARDISO operator from it, the
  analysis once per process.
- workers(): one process per free core, the cores shared with the FEM groups running at once, as many as fit in
  GROUP_MEM_SHARE of the free memory (each holds its own factor and the matrices), and only when it saves more than
  starting them. B-324 (VM uplink 9: Othorn at 20 mm on 6 of 32 threads): when memory caps the processes below the
  cores, each process gets its share of the cores as PARDISO threads (threads_each).
- The frequencies go out in small chunks, interleaved over the range, so the progress moves evenly and the processes
  stay busy to the end. Z, and the field P when it is kept, come back per frequency; the parent adds them in order.
- Results equal to the serial sweep: the same matrices, the same factorisation per frequency (test C4).
"""
from __future__ import annotations

import os
import time

import numpy as np

SWEEP_MIN_S = 4.0                 # parallel only when the serial sweep would take longer than this (s)
SWEEP_START = 2.5                 # s to start the processes and build their operators (spawn, imports, the analysis)
SWEEP_OVERHEAD = 0.4e9            # bytes per process besides its factor (Python, scipy, the matrices)
CHUNKS_PER_WORKER = 4             # chunks per process: progress in steps, the load balanced at the end


class Frozen:
    """The picklable operator of a fem.Interior for a set of frequencies. It borrows fem.Interior's factor, solve and
    PARDISO operator, so a process solves exactly as the parent would."""

    def __init__(self, I, freqs):
        from .fem import NUDGE
        self.K, self.M = I.K.tocsr(), I.M.tocsr()
        self.real = bool(I.real)
        self._real = self.real
        self.air = I.air
        self.terminals = list(I.terminals)
        self.b = {t: np.asarray(I.b[t]) for t in self.terminals}
        self.A = {t: float(I.A[t]) for t in self.terminals}
        self._terms = [(lab, A.tocsr(), None) for lab, A, _th in I.affine_terms()]
        fs = sorted({float(x) for x in freqs} | {float(x) * (1 + NUDGE) for x in freqs})
        self._coefs = {fx: [complex(c) for c in I.coefs(fx)] for fx in fs}
        self.solves, self.solver_note = {}, ""

    def coefs(self, f):
        c = self._coefs.get(float(f))
        if c is None:                                      # (a frequency not in the table: the nearest one's terms)
            k = min(self._coefs, key=lambda x: abs(x - float(f)))
            s = (2 * np.pi * float(f) / self.air.c) ** 2
            c = [1.0, -s] + list(self._coefs[k][2:])
        return [c[0].real, c[1].real] if self.real else c

    def affine_terms(self):
        return self._terms

    def operator(self, f):
        c = self.coefs(f)
        mats = [self.K, self.M] + [A for _l, A, _t in self._terms]
        A = None
        for ci, Mi in zip(c, mats):
            A = Mi * ci if A is None else A + Mi * ci
        return A.astype(float) if self.real else A

    def __getstate__(self):
        d = dict(self.__dict__)
        d.pop("_ops", None)                                # (a process builds its own PARDISO operator)
        return d


def _borrow():
    from .fem import Interior
    for name in ("factor", "factor_nudged", "solve", "_shifted", "rhs"):
        setattr(Frozen, name, getattr(Interior, name))
    Frozen.solver = Interior.solver


_borrow()

_STATE = {}


def threads_each(w: int, cores: int | None = None) -> int:
    """B-324: PARDISO threads per process of a sweep in w processes: the cores shared out, at least 1. A sweep capped
    by memory at 6 processes on 13 cores: 2 threads each, 12 cores busy."""
    if cores is None:
        from .compute import cores as run_cores
        cores = run_cores()
    return max(int(cores) // max(int(w), 1), 1)


def _init(frozen, threads: int = 1):
    """A sweep process: one BLAS thread, PARDISO on `threads` (threads_each), the operator kept for its chunks."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    n = max(int(threads), 1)
    os.environ["MKL_NUM_THREADS"] = str(n)             # (1: sparse_solve.threads_wanted reads it, one thread)
    from .sparse_solve import threads_from
    threads_from(lambda: n)
    _STATE["op"] = frozen


def _chunk(idx: list, freqs: list, keep: bool):
    """Solve these frequencies: [(index, Z, P or None, f used, seconds)], and the process's solver counts."""
    from .tier2 import blas_threads
    with blas_threads(1):
        return _chunk1(idx, freqs, keep)


def _chunk1(idx, freqs, keep):
    from .sparse_solve import threads_seen
    op = _STATE["op"]
    out = []
    for i, fi in zip(idx, freqs):
        t0 = time.perf_counter()
        try:
            Zi, Pi, fu = op.solve(float(fi), keep=True, with_f=True)
        except RuntimeError as ex:
            raise ArithmeticError(f"singular FEM matrix at {fi:.1f} Hz. {ex}") from ex
        out.append((int(i), np.asarray(Zi), np.asarray(Pi) if keep else None, float(fu), time.perf_counter() - t0))
    counts = dict(getattr(op, "solves", {}) or {})
    counts["threads"] = max(threads_seen() or [1])      # (B-324: the PARDISO threads this process used)
    return out, counts, getattr(op, "solver_note", "")


def workers(n_left: int, per_f: float, peak: float, cores: int | None = None, free: float | None = None,
            requested: int = 0) -> int:
    """Processes for the rest of a direct sweep: n_left frequencies at per_f seconds each, a factor of peak bytes.
    cores: the cores this sweep may use (the FEM groups running at once share them); requested > 0: Settings >
    Parallel processes. 1 when it would not save more than starting the processes."""
    if cores is None:
        from .compute import cores as run_cores
        cores = run_cores()
    if free is None:
        from .extract_jobs import available_memory
        free = available_memory()
    from .tier2 import group_share
    fit = int(group_share() * free // max(float(peak) + SWEEP_OVERHEAD, 1.0))
    w = max(1, min(int(requested) if requested > 0 else int(cores), int(cores), fit, n_left))
    serial = n_left * per_f
    if w <= 1 or serial < SWEEP_MIN_S:
        return 1
    if serial - (serial / w + SWEEP_START) <= 0:
        return 1
    return w


def run(I, f, t_first: float, w: int, keep=None, progress=None, stop=None, log=None, threads: int = 1):
    """The direct sweep of f[1:] in w processes, after the parent solved f[0] in t_first seconds (its Z and field
    already taken). Returns (Z list, f list, seconds list, nudged list, solver counts, solver note) of f[1:], in
    frequency order, as the serial loop builds them. progress(i, n, f, rate): rate is the sweep's wall-clock seconds
    per frequency so far, so the time left reads right with several processes. threads: PARDISO's per process
    (threads_each). The counts hold "threads", the most a process used."""
    import multiprocessing as mp
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    from .fem import NUDGE
    n = len(f)
    t_start = time.time() - t_first
    frozen = Frozen(I, f[1:])
    order = list(range(1, n))
    nchunk = max(min(w * CHUNKS_PER_WORKER, len(order)), 1)
    chunks = [order[k::nchunk] for k in range(nchunk)]        # interleaved: each chunk spans the range
    res = {}
    counts = dict(getattr(I, "solves", {}) or {})
    note = getattr(I, "solver_note", "")
    done, nxt = 1, 1
    Z, fs, secs, nudged = [], [], [], []

    def emit():
        """The results ready in frequency order: Z and the field added as the serial loop does."""
        nonlocal nxt
        while nxt in res:
            Zi, Pi, fu, s = res.pop(nxt)
            fi = float(f[nxt])
            if fu != fi:
                nudged.append((fi, fu))
                if log is not None:
                    log(f"{fi:.2f} Hz: f nudged by {NUDGE:g} (cavity mode)")   # text-rule: not shown
            if not np.all(np.isfinite(Zi)):
                raise ArithmeticError(f"no finite FEM solution at {fi:.1f} Hz")
            Z.append(Zi)
            fs.append(fi)
            secs.append(s)
            if keep is not None:
                keep.add(Pi)
            nxt += 1
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=w, mp_context=ctx, initializer=_init, initargs=(frozen, threads)) as ex:
        futs = {ex.submit(_chunk, c, [float(f[i]) for i in c], keep is not None) for c in chunks}
        try:
            while futs:
                if stop is not None and stop():
                    for fu_ in futs:
                        fu_.cancel()
                    break
                ready, futs = wait(futs, timeout=0.5, return_when=FIRST_COMPLETED)
                for fu_ in ready:
                    rows, c, nt = fu_.result()
                    for i, Zi, Pi, fu, s in rows:
                        res[i] = (Zi, Pi, fu, s)
                        done += 1
                    for k_, v in c.items():
                        counts[k_] = max(counts.get(k_, 0), v) if k_ == "threads" else counts.get(k_, 0) + v
                    note = note or nt
                    emit()
                    if progress is not None and rows:
                        progress(done, n, float(f[rows[-1][0]]), (time.time() - t_start) / done)
        finally:
            for fu_ in futs:
                fu_.cancel()
    emit()
    return Z, fs, secs, nudged, counts, note


# ---- the reduced model's direct fallback over several processes (block 3) --------------------------------------------
# The greedy's expansion points stay one after the other: each point's Krylov blocks are orthonormalised against the
# points before it, and points solved apart from each other overlap (A4 10-2000 Hz: 12 points against 6, tier2_rom
# Reduced._next). The direct fallback's frequencies are independent: those go over the processes, the results equal.
ROM_PAR_DOFS = 20000              # the fallback goes parallel from this many mesh points (smaller: the factorisations
#                                   take a fraction of a second, starting processes costs more)
ROM_PAR_MIN = 4                   # and from this many frequencies to solve


class RomPool:
    """The processes of one reduced model's direct fallback (solve): its frequencies are independent."""

    def __init__(self, I, f, w: int, threads: int = 1):
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        self.w = int(w)
        self.ex = ProcessPoolExecutor(max_workers=self.w, mp_context=mp.get_context("spawn"), initializer=_init,
                                      initargs=(Frozen(I, f), int(threads)))

    def solve(self, items: list) -> list:
        """[(index, Z, P, f used, seconds)] of items [(index, f)], in their order: the direct solves."""
        chunks = [items[k::self.w] for k in range(min(self.w, len(items)))]
        futs = [self.ex.submit(_chunk, [i for i, _ in c], [fi for _, fi in c], True) for c in chunks]
        rows = [r for fu in futs for r in fu.result()[0]]
        order = {i: k for k, (i, _) in enumerate(items)}
        return sorted(rows, key=lambda r: order[r[0]])

    def close(self):
        self.ex.shutdown(wait=True, cancel_futures=True)


def rom_workers(ndof: int, peak: float, n_rest: int, cores: int | None = None, free: float | None = None,
                requested: int = 0) -> int:
    """Processes for a reduced model's direct fallback of n_rest frequencies: 1 below ROM_PAR_DOFS mesh points or
    ROM_PAR_MIN frequencies, else within the cores and the memory (each process holds a factor and the matrices)."""
    if ndof < ROM_PAR_DOFS or n_rest < ROM_PAR_MIN:
        return 1
    if cores is None:
        from .compute import cores as run_cores
        cores = run_cores()
    if free is None:
        from .extract_jobs import available_memory
        free = available_memory()
    from .tier2 import group_share
    fit = int(group_share() * free // max(float(peak) + SWEEP_OVERHEAD, 1.0))
    cap = int(requested) if requested > 0 else int(cores)
    return max(1, min(n_rest, cap, int(cores), fit))
