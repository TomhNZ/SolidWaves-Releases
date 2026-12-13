"""Tier 2 reduced model: a frequency sweep of the lossless interior from a few factorisations (docs/engine/tier2_step2/
parallel_gpu.md section 5, research rank 3).

Lossless Tier 2 is affine in s = k^2:  (K - s M) x(s) = B,  P = -j w rho x,  Z(s) = -j w rho B^T x(s)  (B: the terminal
right-hand sides b_t / A_t, fem.Interior.rhs). A multi-point block Krylov basis V matches the moments of x(s) at a few
expansion frequencies f_j: one real factorisation of K - s_j M each, then q blocks X_0 = A_j^-1 B,
X_i = A_j^-1 M X_(i-1), orthonormalised (block Gram-Schmidt twice, dependent columns dropped). The Galerkin projection
K_r = V^T K V, M_r = V^T M V, B_r = V^T B is tiny and dense; each frequency costs one small solve,
y(s) = (K_r - s M_r)^-1 B_r, x = V y. Symmetric Galerkin: the Z error is quadratic in the state error
(Z - Z_r = -j w rho r^T A^-1 r with V^T r = 0).

The check is the full-size residual at every frequency of the grid, as a normwise backward error

    eta(f) = max over terminals  ||(K - s M) V y - B|| / ((||K||_1 + s ||M||_1) ||V y|| + ||B||)

(1-norms of K and M, 2-norms of the vectors; ||V y|| = ||y||, V orthonormal; the residual norm from the reduced space,
Residual, 2c; for these symmetric FEM matrices ||K||_1 is 1.9-2.3x ||K||_2, so eta is
about half the 2-norm backward error and the tolerance about 2x looser than it reads). Why not the plain ||r|| / ||B||:
x is large at low f (the all-Neumann cavity, K singular), so the same relative residual means a much smaller error
there. The ratio (||K|| + s ||M||) ||x|| / ||B|| is 6e5-3e6 at 10 Hz, 2.5e4 at 100 Hz, 5e3 at 400 Hz (A1, A4, A5), so
eta 1e-10 allows ||r|| / ||B|| up to about 3e-4 at 10 Hz, 3e-6 at 100 Hz and 4e-7 at 400 Hz (the direct solve reaches
2e-11 to 8e-11 at 10 Hz). A plain-residual greedy at a tight tolerance therefore keeps adding points at 10-15 Hz.

What eta bounds: Z, through the symmetric Galerkin error (quadratic in the state error); not the field V y, whose error
is only linear in it. The field errors measured on the fixtures are small (<= 2.3e-10) because the bases converge far
below the tolerance, not because eta guarantees it. Near a closed-cavity mode (|f / f_mode - 1| below about 1e-6) eta
stays flat while the Z error of both the reduced model and the direct solve grows like 1 / delta (the direct solve's own
rounding floor; the reduced model was the closer of the two to a long-double reference in 13 of 15 such points): compare
such points against a refined reference or leave them out, eta is no near-pole Z bound.

The greedy starts at f_min, the geometric middle and f_max, adds the frequency of the largest eta until max eta <=
ROM_TOL, at most ROM_MAX_FACT factorisations and a basis of at most ROM_BASIS_BYTES (tier2._sweep_reduced lowers it to
ROM_MEM_SHARE of the free memory); a frequency whose eta stays above the tolerance is solved directly (its Z and field
are the direct solve's). Each point adds rom_blocks(nt) Krylov blocks: at least ROM_BLOCKS, more for few terminals, so
that a point adds about ROM_COLS_PER_POINT columns (a wide band with many cavity modes: A4 10-2000 Hz, 43 modes, one
terminal: 4 blocks hit the 12-point cap with 43 frequencies solved directly, 19 s; 16 blocks 6 points, no fallback,
2.3 s). An expansion point at an exact cavity mode (singular factorisation) is nudged to f (1 + NUDGE) like the direct
path. ROM_TOL 1e-10: the direct solve itself reaches eta 1e-16..1e-14; at 1e-10 Z agreed with the direct solve to
< 1e-10 on every test case (test_v92: A1, A2, A4, A5, Sealed_box, Ported_Box, FINAL; off-pole), and the greedy needs at
most one factorisation more than at 1e-8.

With losses (step 3, ReducedLossy; docs/engine/tier2_step3.md) the operator is A(f) = K - s M + sum_j theta_j(f) A_j
(fem.Interior.affine_terms: wall boundary layer, stuffing per region, box loss), complex symmetric and not affine in s.
Each expansion point is a complex factorisation of A(f_j); its Krylov blocks X_0 = A_j^-1 B, X_i = A_j^-1 M X_(i-1) are
complex and their real and imaginary parts are appended to V, so V stays real and every projected matrix
V^T A_j V real symmetric (structure-preserving: the reduced operator is complex symmetric like the full one). Each
matrix is projected once; a frequency costs the small complex sum and solve. The check is the same backward error on
the full A(f), its norm the sum of the terms' (||K||_1 + s ||M||_1 + sum |theta_j| ||A_j||_1); the same greedy, cap
and direct fallback (complex direct solves). The lossless path (Reduced) is untouched.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

ROM_TOL = 1e-10                 # backward error at which the greedy stops (module docstring)
ROM_MAX_FACT = 16               # expansion points at most (with the basis cap); frequencies still above the tolerance
#                                 are solved directly
ROM_BLOCKS = 4                  # Krylov blocks (moments) per expansion point at least (rom_blocks)
ROM_COLS_PER_POINT = 16         # columns a point adds (blocks x terminals) at least: few terminals take deeper blocks
ROM_EXPECTED = 3                # factorisations expected for the popup's estimate of a band with few cavity modes ...
ROM_EXPECTED_NT = 4             # ... plus one per this many terminals beyond the first; more for many modes
#                                 (expected_factorisations). B-332, VM uplink 9 (3.12): 3 on 8 of 11 groups with 2-4
#                                 terminals, 4 on SKRAM (5 terminals) and Skhorn's Air 3, 5 on AUT2017 (11 terminals).
#                                 Before: 5 for all (research: 4 on FINAL, the mid chamber, A1-A5: 3-6, test_v92)
ROM_BASIS_BYTES = 1.0e9         # V (ndof x columns x 8 B) at most: no more points beyond it (then direct fallback)
ROM_MEM_SHARE = 0.25            # and at most this share of the free memory (tier2._sweep_reduced)
DEFLATE = 1e-10                 # a new basis column whose part outside V is below this (unit columns) is dropped
CHUNK_BYTES = 64e6              # the residual check's dense blocks (V y and its products) at most this
RESID_SHARE = 1.0               # B-353: the check's factor Q of [B, K V, M V, A_j V] (Residual) within this share of the
#                                 memory budget free now (default_room; tier2._sweep_reduced also holds it to the plan's
#                                 budget). Above it the check forms V y and its products at full size, the full check.
#                                 Before, a fixed 1 GB: Skhorn's Air 3 needed 1.00 GB, TH18 at 20 mm 1.01 GB, and the full
#                                 check took 37-47 s of their 57-108 s sweep on the VM against 2-8 s


def check_bytes(ndof: int, nt: int, nmats: int, cols: int) -> float:
    """The check's factor (Residual): 8 B x mesh points x its columns, terminals + operator matrices x basis columns."""
    return 8.0 * float(ndof) * (int(nt) + int(nmats) * int(cols))


def check_peak(ndof: int, nt: int, nmats: int, cols: int, new: int | None = None) -> float:
    """The check's memory at its largest while the factor grows to `cols` basis columns, `new` of them added at the
    last update (Residual.update): the factor so far, plus the new block and its copy below the old rows (the first
    update builds the factor in place). new None: the last of ROM_EXPECTED points' share."""
    q = check_bytes(ndof, nt, nmats, cols)
    if new is None:
        new = int(math.ceil(cols / ROM_EXPECTED)) if cols else 0
    if new >= cols:
        return q
    return q + 2.0 * 8.0 * float(ndof) * int(nmats) * int(new)


def default_room(held: float = 0.0) -> float:
    """B-353: the bytes the check's factor may take: what it holds already plus RESID_SHARE of the memory budget free
    now (compute.memory_budget). The full check when memory is really short."""
    from .compute import memory_budget
    return float(held) + RESID_SHARE * memory_budget()


def rom_blocks(nt: int) -> int:
    """Krylov blocks per expansion point for nt terminals: ROM_BLOCKS, more when nt is small (ROM_COLS_PER_POINT)."""
    return max(ROM_BLOCKS, int(math.ceil(ROM_COLS_PER_POINT / max(int(nt), 1))))


def weyl_modes(volume: float, f_lo: float, f_hi: float, c: float = 343.0) -> float:
    """Closed-cavity modes between f_lo and f_hi Hz in a volume (m^3), Weyl's leading term 4 pi V f^3 / (3 c^3)."""
    return 4 * math.pi * max(volume, 0.0) * (max(f_hi, 0.0) ** 3 - max(f_lo, 0.0) ** 3) / (3 * c ** 3)


def expected_factorisations(volume: float = 0.0, f_lo: float = 0.0, f_hi: float = 0.0, nt: int = 1,
                            c: float = 343.0) -> int:
    """The popup's factorisations of a reduced-model sweep: ROM_EXPECTED plus one per ROM_EXPECTED_NT terminals, or for a band with many cavity modes the
    three start points plus one per rom_blocks(nt) x nt modes (each point's columns resolve about as many modes; A4
    10-2000 Hz, 43 modes, 16 columns per point: 3 + 3 = 6, measured 6; rounded), at most ROM_MAX_FACT."""
    nt = max(int(nt), 1)
    modes = weyl_modes(volume, f_lo, f_hi, c)
    more = math.floor(modes / (rom_blocks(nt) * nt) + 0.5)   # B-332: rounded, under half a point's modes none (TH18
    return int(min(max(ROM_EXPECTED + (nt - 1) // ROM_EXPECTED_NT, 3 + more), ROM_MAX_FACT))   # 0.3 modes, 3 points)


def _norm1(A) -> float:
    return float(abs(A).sum(axis=0).max())


def _orth(V, W):
    """W's columns orthonormalised against V and each other (Gram-Schmidt twice, then an SVD of the QR factor: the
    dependent directions dropped). Returns the new columns (ndof, m), m <= W's."""
    W = np.array(W, float)
    n = np.linalg.norm(W, axis=0)
    W = W[:, n > 0] / n[n > 0]
    for _ in range(2):
        if V.shape[1]:
            W -= V @ (V.T @ W)
    if not W.shape[1]:
        return W
    Q, R = np.linalg.qr(W)
    U, S, _ = np.linalg.svd(R)
    keep = S > DEFLATE
    W = Q @ U[:, keep]
    if V.shape[1] and W.shape[1]:
        W -= V @ (V.T @ W)
        W, _ = np.linalg.qr(W)
    return W


class Residual:
    """The check's residuals in the reduced space (2c, 19.11). Every residual of the grid is a combination of the same
    full-size columns: r(f) = [B, A_0 V, A_1 V, ...] z(f) with z = [-e_t; c_0(f) y; c_1(f) y; ...] (A_0 = K, A_1 = M,
    then the loss terms, c_j the operator's coefficients). With W = [B, A_j V] = Q R (Q orthonormal), ||r|| = ||R z||:
    one small triangular product per frequency instead of the sparse products of V y at full size. The factor grows with
    the basis (Householder blocks, update), so each check pays only for the columns added since the last. Householder
    keeps the error per column at round-off of that column, so ||R z|| matches the explicit residual to about 1e-16 of
    the check's denominator, far below ROM_TOL."""

    def __init__(self, mats, B, room=None):
        self.mats, self.B = list(mats), np.asarray(B, float)
        self.ndof, self.nt = self.B.shape
        self.room = default_room if room is None else room  # room(held bytes) -> bytes the factor may take (B-353)
        self.ok = os.environ.get("SOLIDWAVES_ROM_CHECK") != "full"   # full: the explicit check (tests compare the two)
        self.peak = 0.0                                   # the largest check_peak allowed so far (the record's)
        self.release()

    def release(self):
        """The factor's memory freed (once the greedy is done); a later check builds it again."""
        self.blocks = []                                  # Householder blocks (reflectors, tau, first row)
        self.R = np.zeros((0, 0))
        self.term, self.vcol, self.r = np.zeros(0, int), np.zeros(0, int), 0

    def held(self) -> float:
        """The factor's bytes now (its Householder blocks)."""
        return float(sum(raw.nbytes for raw, _t, _o in self.blocks))

    def fits(self, r: int) -> bool:
        """The factor grown to r basis columns within its room (check_peak against room(held)); False: the full
        check."""
        if not self.ok:
            return False
        need = check_peak(self.ndof, self.nt, len(self.mats), r, r - self.r if self.blocks else r)
        room = self.room(self.held()) if callable(self.room) else float(self.room)
        if need > room:
            return False
        self.peak = max(self.peak, need)
        return True

    @staticmethod
    def _apply_qt(raw, tau, X):
        """Q^T X in place for one Householder block (LAPACK ormqr)."""
        from scipy.linalg import lapack
        _cq, work, _info = lapack.dormqr("L", "T", raw, tau, X, -1)
        cq, _work, info = lapack.dormqr("L", "T", raw, tau, X, max(int(work[0]), 1), overwrite_c=1)
        if info != 0:
            raise ArithmeticError(f"ormqr info {info}")
        return cq

    def update(self, V):
        """W extended by the operator products of V's new columns, and its QR factor with them: the earlier
        Householder reflectors applied to the new columns, then a QR of the rows below. Householder keeps Q orthogonal
        to round-off even when the new columns are nearly in the span of the old (a Krylov basis converging to cavity
        modes: K v close to s M v), where Gram-Schmidt against the old Q would not."""
        import scipy.linalg as sla
        r = V.shape[1]
        if r <= self.r:
            return
        if not self.fits(r):
            self.release()                                # the factor's memory back: the full check from here on
            self.ok = False
            return
        Vn = V[:, self.r:r]
        first = not self.blocks
        m0, k = (self.nt if first else 0), r - self.r
        X = np.empty((self.ndof, m0 + len(self.mats) * k), order="F")   # each product written in place (B-353: no
        term = [np.full(self.nt, -1)] if first else []                  # list of them and a stacked copy)
        vcol = [np.arange(self.nt)] if first else []
        if first:
            X[:, :m0] = self.B
        for j, A in enumerate(self.mats):
            X[:, m0 + j * k:m0 + (j + 1) * k] = np.asarray(A @ Vn)
            term.append(np.full(k, j))
            vcol.append(np.arange(self.r, r))
        c0 = self.R.shape[0]
        for raw, tau, off in self.blocks:
            X[off:] = self._apply_qt(raw, tau, np.asfortranarray(X[off:]))
        C = X[:c0].copy()
        Y = np.asfortranarray(X[c0:])
        del X
        m = Y.shape[1]
        (raw, tau), _r = sla.qr(Y, mode="raw", overwrite_a=True, check_finite=False)
        k = min(m, raw.shape[0])
        Rn = np.zeros((m, m))
        Rn[:k] = np.triu(raw[:k])
        R = np.zeros((c0 + m, c0 + m))
        R[:c0, :c0], R[:c0, c0:], R[c0:, c0:] = self.R, C, Rn
        self.blocks.append((raw, tau, c0))
        self.R = R
        self.term = np.concatenate([self.term] + term)
        self.vcol = np.concatenate([self.vcol] + vcol)
        self.r = r

    def norms(self, Y, coef) -> np.ndarray:
        """||r|| per frequency and terminal: Y (n, r, nt) the reduced solutions, coef (n, terms) the operator's
        coefficients. Returns (n, nt)."""
        n = Y.shape[0]
        Z = np.zeros((n, len(self.term), self.nt), complex if np.iscomplexobj(Y) or np.iscomplexobj(coef) else float)
        b = self.term < 0
        Z[:, np.nonzero(b)[0], self.vcol[b]] = -1.0
        t = np.nonzero(~b)[0]
        Z[:, t, :] = coef[:, self.term[t]][:, :, None] * Y[:, self.vcol[t], :]
        if not np.iscomplexobj(Z):
            return np.linalg.norm(self.R @ Z, axis=1)
        return np.sqrt(np.linalg.norm(self.R @ Z.real, axis=1) ** 2 + np.linalg.norm(self.R @ Z.imag, axis=1) ** 2)


class Reduced:
    """The reduced model of a fem.Interior (lossless) on a frequency grid: build() runs the greedy; then Z, the field
    coefficients and the record's numbers. I.real must be True (the operator K - k^2 M)."""

    def __init__(self, I, f, tol: float = ROM_TOL, max_fact: int = ROM_MAX_FACT, blocks: int | None = None,
                 basis_bytes: float = ROM_BASIS_BYTES, check_room=None):
        if not I.real:
            raise ValueError("the reduced model needs lossless air")
        self.I = I
        self.f = np.asarray(f, float)
        self.s = (2 * np.pi * self.f / I.air.c) ** 2
        self.K, self.M = I.K.tocsr(), I.M.tocsr()
        self.B = I.rhs()
        self.nK, self.nM = _norm1(self.K), _norm1(self.M)
        self.nB = np.linalg.norm(self.B, axis=0)
        self.ndof, self.nt = self.B.shape
        self.tol, self.max_fact = float(tol), int(max_fact)
        self.blocks = rom_blocks(self.nt) if blocks is None else int(blocks)
        self.max_cols = max(int(basis_bytes // (8 * self.ndof)), self.blocks * self.nt)
        self._buf = np.zeros((self.ndof, 0), order="F")     # V's storage: columns appended in place (_append)
        self.V = self._buf[:, :0]
        self.Kr = self.Mr = np.zeros((0, 0))
        self.Br = np.zeros((0, self.nt))
        self.points = []                                  # [(f asked, f factorised)]
        self.t_factor = []                                # seconds per factorisation (with its Krylov solves)
        self.t_check = 0.0
        self.direct = {}                                  # grid index -> X (ndof, nt) solved directly
        self.nudged = []                                  # [(f, f used)] of the direct solves nudged
        self.eta = np.full(len(self.f), np.inf)
        self.Y = None
        self.res = Residual([self.K, self.M], self.B, check_room)
        self.pool = None                                  # tier2_sweep.RomPool: the direct fallback in parallel

    def coef(self, idx) -> np.ndarray:
        """(n, 2) the operator's coefficients [1, -s] at the grid indices idx (Residual.norms)."""
        return np.stack([np.ones(len(idx)), -self.s[idx]], axis=1)

    def denom(self, idx) -> np.ndarray:
        """(n,) the backward error's operator norm ||K||_1 + s ||M||_1 at the grid indices idx."""
        return self.nK + self.s[idx] * self.nM

    def _eta_reduced(self, ok) -> bool:
        """eta at the indices ok from the reduced residuals (Residual); False when the factor would not fit."""
        self.res.update(self.V)
        if not self.res.ok or not len(ok):
            return self.res.ok
        ii = np.asarray(ok, int)
        per = max(int(CHUNK_BYTES // (16 * max(len(self.res.term), 1) * self.nt)), 1)
        for a in range(0, len(ii), per):
            jj = ii[a:a + per]
            Y = self.Y[jj]
            nr = self.res.norms(Y, self.coef(jj))                          # (n, nt)
            nx = np.linalg.norm(Y, axis=1)                                 # ||V y|| = ||y||: V orthonormal
            eta = nr / (self.denom(jj)[:, None] * nx + self.nB[None, :])
            self.eta[jj] = eta.max(axis=1)
        return True

    # ---- the basis -----------------------------------------------------------------------------------------------
    def expand(self, i: int):
        """One expansion point at grid index i: a factorisation (nudged at an exact mode), self.blocks Krylov blocks
        (rom_blocks), each appended to V and the projection as it is made."""
        from .fem import NUDGE
        t0 = time.perf_counter()
        lu, fu = self.I.factor_nudged(float(self.f[i]), NUDGE)
        self.points.append((float(self.f[i]), fu))
        X = lu.solve(self.B)
        for b in range(self.blocks):
            room = self.max_cols - self.V.shape[1]
            if room <= 0:
                break
            W = _orth(self.V, X)[:, :room]
            if not W.shape[1]:
                break
            MW = self._append(W)
            if b + 1 < self.blocks:
                X = lu.solve(MW)
        del lu
        self.t_factor.append(time.perf_counter() - t0)

    def _append(self, W) -> np.ndarray:
        """W's columns appended to V in place (the buffer grows by half when full: no full copy per block) and the
        Galerkin projection extended by their blocks (K_r = V^T K V, M_r = V^T M V, B_r = V^T B: only W's products, no
        K V of the whole basis). Returns M W."""
        r, m = self.V.shape[1], W.shape[1]
        if r + m > self._buf.shape[1]:
            cap = min(max(r + m, int(1.5 * self._buf.shape[1]), 4 * self.blocks * self.nt), max(self.max_cols, r + m))
            buf = np.empty((self.ndof, cap), order="F")
            buf[:, :r] = self._buf[:, :r]
            self._buf = buf
        self._buf[:, r:r + m] = W
        V0, self.V = self.V, self._buf[:, :r + m]
        KW, MW = np.asarray(self.K @ W), np.asarray(self.M @ W)
        self.Kr, self.Mr = self._grow(self.Kr, V0.T @ KW, W.T @ KW), self._grow(self.Mr, V0.T @ MW, W.T @ MW)
        self.Br = np.vstack([self.Br, W.T @ self.B])
        return MW

    @staticmethod
    def _grow(A, C, D):
        """[[A, C], [C^T, D]] with D symmetrised."""
        r, m = C.shape
        out = np.empty((r + m, r + m))
        out[:r, :r], out[:r, r:], out[r:, :r], out[r:, r:] = A, C, C.T, (D + D.T) / 2
        return out

    # ---- evaluation and the residual check --------------------------------------------------------------------------
    def reduced_solve(self, s: float):
        import scipy.linalg as sla
        try:
            y = sla.solve(self.Kr - s * self.Mr, self.Br, assume_a="sym", check_finite=False)
        except (np.linalg.LinAlgError, sla.LinAlgError, ValueError):
            return None
        return y if np.all(np.isfinite(y)) else None

    def check(self, idx=None):
        """y and eta at the grid indices idx (all by default); self.Y (nf, r, nt), self.eta updated."""
        t0 = time.perf_counter()
        self.check_runs = getattr(self, "check_runs", 0) + 1
        idx = np.arange(len(self.f)) if idx is None else np.asarray(idx, int)
        r = self.V.shape[1]
        if self.Y is None or self.Y.shape[1] != r:
            self.Y = np.zeros((len(self.f), r, self.nt))
        ok = []
        for i in idx:
            y = self.reduced_solve(self.s[i])
            if y is None:
                self.eta[i] = np.inf
                self.Y[i] = 0.0
            else:
                self.Y[i] = y
                ok.append(i)
        if self._eta_reduced(ok):
            self.t_check += time.perf_counter() - t0
            return self.eta
        per = max(int(CHUNK_BYTES // (3 * 8 * self.ndof * self.nt)), 1)
        for a in range(0, len(ok), per):
            ii = np.asarray(ok[a:a + per])
            Yc = np.concatenate([self.Y[i] for i in ii], axis=1)            # (r, c nt)
            X = self.V @ Yc
            sc = np.repeat(self.s[ii], self.nt)
            R = np.asarray(self.K @ X) - np.asarray(self.M @ X) * sc - np.tile(self.B, len(ii))
            nx = np.linalg.norm(X, axis=0)
            eta = np.linalg.norm(R, axis=0) / ((self.nK + sc * self.nM) * nx + np.tile(self.nB, len(ii)))
            self.eta[ii] = eta.reshape(len(ii), self.nt).max(axis=1)
        self.t_check += time.perf_counter() - t0
        return self.eta

    def initial(self) -> list[int]:
        """f_min, the geometric middle and f_max (fewer on a short grid)."""
        n = len(self.f)
        if n <= 2:
            return list(range(n))
        mid = int(np.argmin(np.abs(np.log(self.f) - 0.5 * (np.log(self.f[0]) + np.log(self.f[-1])))))
        return sorted({0, mid, n - 1})

    def _next(self) -> list[int]:
        """The next expansion point: the largest eta of a frequency not yet expanded. One at a time, each point's
        Krylov blocks orthonormalised against all points before it. Tried 20.11: the first three points or several
        per round in parallel processes, each point's blocks then independent of the others. Their spaces overlap:
        A4 10-2000 Hz eta 9e-3 against 1e-3 after the first three, 12 points against 6 in all. The greedy stays
        serial."""
        done = {p for p, _ in self.points}
        cand = [int(i) for i in np.argsort(-self.eta) if float(self.f[i]) not in done and self.eta[i] > self.tol]
        return cand[:1]

    def build(self, progress=None, stop=None, log=None, expected: int = ROM_EXPECTED):
        """The greedy (module docstring); progress(done, expected, f, t_factor) after each factorisation; stop() True
        ends it (self.stopped). The frequencies whose eta stays above the tolerance are solved directly (solve_rest),
        with self.pool (tier2_sweep.RomPool) over several processes."""
        self.stopped = False
        todo = self.initial()
        while True:
            for i in todo:
                if stop is not None and stop():
                    self.stopped = True
                    return self
                self.expand(i)
                if progress is not None:
                    progress(len(self.points), max(expected, len(self.points) + 1), float(self.f[i]),
                             float(np.mean(self.t_factor)))
            self.check()
            worst = float(np.max(self.eta))
            if worst <= self.tol:
                break
            if len(self.points) >= self.max_fact or self.V.shape[1] >= self.max_cols:
                break
            todo = self._next()
            if not todo:
                break
        self.check_cols = len(self.res.term) if self.res.ok else 0
        self.check_peak = float(self.res.peak) if self.res.ok else 0.0
        self.res.release()
        return self

    def solve_rest(self, stop=None, progress=None):
        """The direct fallback: every frequency whose eta is above the tolerance solved by its own factorisation (nudged
        at an exact mode), its eta that of the direct solve."""
        from .fem import NUDGE
        bad = [int(i) for i in np.nonzero(~(self.eta <= self.tol))[0]]
        if self._rest_pool(bad, progress):
            return self
        for k, i in enumerate(bad):
            if stop is not None and stop():
                self.stopped = True
                return self
            t0 = time.perf_counter()
            lu, fu = self.I.factor_nudged(float(self.f[i]), NUDGE)
            X = lu.solve(self.B)
            del lu
            self.t_factor.append(time.perf_counter() - t0)
            if fu != float(self.f[i]):
                self.nudged.append((float(self.f[i]), fu))
            s = (2 * np.pi * fu / self.I.air.c) ** 2
            R = np.asarray(self.K @ X) - s * np.asarray(self.M @ X) - self.B
            self.eta[i] = float((np.linalg.norm(R, axis=0) / ((self.nK + s * self.nM) * np.linalg.norm(X, axis=0)
                                                              + self.nB)).max())
            self.direct[i] = (X, fu)
            if progress is not None:
                progress(k + 1, len(bad), float(self.f[i]), float(self.t_factor[-1]))
        return self

    def _rest_pool(self, bad: list, progress=None) -> bool:
        """The direct fallback's frequencies over the pool's processes (tier2_sweep.RomPool.solve): x from the field P
        = -j w rho x, eta of the full operator as the serial fallback. False when there is no pool or one frequency."""
        if self.pool is None or len(bad) < 2:
            return False
        rho = self.I.air.rho
        lossy = not self.I.real
        for k, (i, _Z, P, fu, t) in enumerate(self.pool.solve([(i, float(self.f[i])) for i in bad])):
            X = np.asarray(P) / (-1j * 2 * np.pi * fu * rho)
            s = (2 * np.pi * fu / self.I.air.c) ** 2
            if lossy:
                self.eta[i] = float(self._eta(X, np.full(self.nt, s), np.tile(self.theta(fu), (self.nt, 1))).max())
            else:
                X = np.ascontiguousarray(X.real)
                R = np.asarray(self.K @ X) - s * np.asarray(self.M @ X) - self.B
                self.eta[i] = float((np.linalg.norm(R, axis=0) / ((self.nK + s * self.nM) * np.linalg.norm(X, axis=0)
                                                                  + self.nB)).max())
            if fu != float(self.f[i]):
                self.nudged.append((float(self.f[i]), fu))
            self.direct[i] = (X, fu)
            self.t_factor.append(float(t))
            if progress is not None:
                progress(k + 1, len(bad), float(self.f[i]), float(t))
        return True

    # ---- results ---------------------------------------------------------------------------------------------------
    def f_used(self, i: int) -> float:
        d = self.direct.get(i)
        return float(d[1]) if d is not None else float(self.f[i])

    def Z(self) -> np.ndarray:
        """(nf, nt, nt) Z = -j w rho B^T x (the direct solve's x where solved directly)."""
        rho = self.I.air.rho
        out = np.zeros((len(self.f), self.nt, self.nt), complex)
        for i in range(len(self.f)):
            fu = self.f_used(i)
            G = self.B.T @ self.direct[i][0] if i in self.direct else self.Br.T @ self.Y[i]
            out[i] = -1j * 2 * np.pi * fu * rho * G
        return out

    def field(self):
        """(Vf (ndof, r + nt x n_direct) float64, Yf (nf, r + ..., nt) complex): P(f_i) = Vf @ Yf[i] (the field as the
        direct path's P = -j w rho x; the directly solved frequencies' x appended as columns of their own)."""
        rho = self.I.air.rho
        r = self.V.shape[1]
        extra = sorted(self.direct)
        Vf = np.hstack([self.V] + [self.direct[i][0] for i in extra]) if extra else self.V
        Yf = np.zeros((len(self.f), Vf.shape[1], self.nt), complex)
        for i in range(len(self.f)):
            w = -1j * 2 * np.pi * self.f_used(i) * rho
            if i in self.direct:
                j = r + extra.index(i) * self.nt
                Yf[i, j:j + self.nt] = w * np.eye(self.nt)
            else:
                Yf[i, :r] = w * self.Y[i]
        return Vf, Yf

    def summary(self) -> dict:
        return dict(method="reduced", factorisations=len(self.points) + len(self.direct), points=list(self.points),
                    basis=int(self.V.shape[1]), residual_max=float(np.max(self.eta)) if len(self.eta) else 0.0,
                    direct_f=[float(self.f[i]) for i in sorted(self.direct)], tol=self.tol,
                    t_factor=float(np.mean(self.t_factor)) if self.t_factor else 0.0, t_check=float(self.t_check),
                    check_cols=int(getattr(self, "check_cols", 0)), check_mats=len(self.res.mats),
                    check_runs=int(getattr(self, "check_runs", 0)), check_peak=float(getattr(self, "check_peak", 0.0)))


def log_line(summ: dict) -> str:
    """'reduced model, 5 factorisations, max residual 3e-10; 0 frequencies solved directly'."""
    nd = len(summ.get("direct_f", []))
    pts = ", ".join(f"{p:.0f}" for p, _ in summ.get("points", []))
    return (f"reduced model, {summ['factorisations']} factorisation{'s' if summ['factorisations'] != 1 else ''}, "
            f"max residual {summ['residual_max']:.0e}; {nd} frequenc{'ies' if nd != 1 else 'y'} solved directly "
            f"(expansion points {pts} Hz, basis {summ['basis']})")     # text-rule: not shown (a debug line)


class ReducedLossy(Reduced):
    """The reduced model of a lossy fem.Interior (module docstring): V real (the real and imaginary parts of the complex
    Krylov blocks), each affine term projected once, the backward error on the full lossy operator."""

    def __init__(self, I, f, tol: float = ROM_TOL, max_fact: int = ROM_MAX_FACT, blocks: int | None = None,
                 basis_bytes: float = ROM_BASIS_BYTES, check_room=None):
        self.I = I
        self.f = np.asarray(f, float)
        self.s = (2 * np.pi * self.f / I.air.c) ** 2
        self.K, self.M = I.K.tocsr(), I.M.tocsr()
        self.terms = [(lab, A.tocsr(), th) for lab, A, th in I.affine_terms()]
        self.TH = np.array([np.broadcast_to(np.asarray(th(self.f), complex), self.f.shape) for _l, _A, th in self.terms],
                           complex).T.reshape(len(self.f), len(self.terms))     # (nf, terms)
        self.B = I.rhs()
        self.Bc = self.B.astype(complex)
        self.nK, self.nM = _norm1(self.K), _norm1(self.M)
        self.nA = np.array([_norm1(A) for _l, A, _t in self.terms])
        self.nB = np.linalg.norm(self.B, axis=0)
        self.ndof, self.nt = self.B.shape
        self.tol, self.max_fact = float(tol), int(max_fact)
        self.blocks = rom_blocks(self.nt) if blocks is None else int(blocks)
        self.max_cols = max(int(basis_bytes // (8 * self.ndof)), 2 * self.blocks * self.nt)
        self._buf = np.zeros((self.ndof, 0), order="F")
        self.V = self._buf[:, :0]
        self.Kr = self.Mr = np.zeros((0, 0))
        self.Ar = [np.zeros((0, 0)) for _ in self.terms]
        self.Br = np.zeros((0, self.nt))
        self.points, self.t_factor, self.t_check = [], [], 0.0
        self.direct, self.nudged = {}, []
        self.eta = np.full(len(self.f), np.inf)
        self.Y = None
        self.res = Residual([self.K, self.M] + [A for _l, A, _t in self.terms], self.B, check_room)
        self.pool = None

    def coef(self, idx) -> np.ndarray:
        return np.concatenate([np.ones((len(idx), 1)), -self.s[idx][:, None], self.TH[idx]], axis=1)

    def denom(self, idx) -> np.ndarray:
        return self.nK + self.s[idx] * self.nM + np.abs(self.TH[idx]) @ self.nA

    def theta(self, f: float) -> np.ndarray:
        return np.array([complex(th(float(f))) for _l, _A, th in self.terms], complex)

    def expand(self, i: int):
        """A complex factorisation at grid index i (nudged at an exact mode), self.blocks complex Krylov blocks, each
        appended to V as its real and imaginary parts."""
        from .fem import NUDGE
        t0 = time.perf_counter()
        lu, fu = self.I.factor_nudged(float(self.f[i]), NUDGE)
        self.points.append((float(self.f[i]), fu))
        X = lu.solve(self.Bc)
        for b in range(self.blocks):
            room = self.max_cols - self.V.shape[1]
            if room <= 0:
                break
            W = _orth(self.V, np.hstack([X.real, X.imag]))[:, :room]
            if not W.shape[1]:
                break
            self._append(W)
            if b + 1 < self.blocks:
                n = np.linalg.norm(X, axis=0)
                X = lu.solve(np.asarray(self.M @ (X / np.where(n > 0, n, 1.0)), complex))
        del lu
        self.t_factor.append(time.perf_counter() - t0)

    def _append(self, W) -> np.ndarray:
        r, m = self.V.shape[1], W.shape[1]
        if r + m > self._buf.shape[1]:
            cap = min(max(r + m, int(1.5 * self._buf.shape[1]), 8 * self.blocks * self.nt), max(self.max_cols, r + m))
            buf = np.empty((self.ndof, cap), order="F")
            buf[:, :r] = self._buf[:, :r]
            self._buf = buf
        self._buf[:, r:r + m] = W
        V0, self.V = self.V, self._buf[:, :r + m]
        KW, MW = np.asarray(self.K @ W), np.asarray(self.M @ W)
        self.Kr, self.Mr = self._grow(self.Kr, V0.T @ KW, W.T @ KW), self._grow(self.Mr, V0.T @ MW, W.T @ MW)
        for j, (_l, A, _t) in enumerate(self.terms):
            AW = np.asarray(A @ W)
            self.Ar[j] = self._grow(self.Ar[j], V0.T @ AW, W.T @ AW)
        self.Br = np.vstack([self.Br, W.T @ self.B])
        return MW

    def reduced_matrix(self, i: int) -> np.ndarray:
        A = self.Kr - self.s[i] * self.Mr + 0j
        for j in range(len(self.terms)):
            A = A + self.TH[i, j] * self.Ar[j]
        return A

    def reduced_solve_at(self, i: int):
        import scipy.linalg as sla
        try:
            y = sla.solve(self.reduced_matrix(i), self.Br.astype(complex), assume_a="sym", check_finite=False)
        except (np.linalg.LinAlgError, sla.LinAlgError, ValueError):
            return None
        return y if np.all(np.isfinite(y)) else None

    def _eta(self, X, s, TH) -> np.ndarray:
        """Backward errors (columns of X) of the full lossy operator at s (per column) and theta TH (columns, terms)."""
        R = np.asarray(self.K @ X) - np.asarray(self.M @ X) * s
        nA = self.nK + s * self.nM
        for j, (_l, A, _t) in enumerate(self.terms):
            R = R + np.asarray(A @ X) * TH[:, j]
            nA = nA + np.abs(TH[:, j]) * self.nA[j]
        R = R - np.tile(self.B, X.shape[1] // self.nt)
        return np.linalg.norm(R, axis=0) / (nA * np.linalg.norm(X, axis=0) + np.tile(self.nB, X.shape[1] // self.nt))

    def check(self, idx=None):
        t0 = time.perf_counter()
        self.check_runs = getattr(self, "check_runs", 0) + 1
        idx = np.arange(len(self.f)) if idx is None else np.asarray(idx, int)
        r = self.V.shape[1]
        if self.Y is None or self.Y.shape[1] != r:
            self.Y = np.zeros((len(self.f), r, self.nt), complex)
        ok = []
        for i in idx:
            y = self.reduced_solve_at(int(i))
            if y is None:
                self.eta[i] = np.inf
                self.Y[i] = 0.0
            else:
                self.Y[i] = y
                ok.append(i)
        if self._eta_reduced(ok):
            self.t_check += time.perf_counter() - t0
            return self.eta
        per = max(int(CHUNK_BYTES // (6 * 16 * self.ndof * self.nt)), 1)
        for a in range(0, len(ok), per):
            ii = np.asarray(ok[a:a + per])
            Yc = np.concatenate([self.Y[i] for i in ii], axis=1)
            X = self.V @ Yc.real + 1j * (self.V @ Yc.imag)
            eta = self._eta(X, np.repeat(self.s[ii], self.nt), np.repeat(self.TH[ii], self.nt, axis=0))
            self.eta[ii] = eta.reshape(len(ii), self.nt).max(axis=1)
        self.t_check += time.perf_counter() - t0
        return self.eta

    def solve_rest(self, stop=None, progress=None):
        from .fem import NUDGE
        bad = [int(i) for i in np.nonzero(~(self.eta <= self.tol))[0]]
        if self._rest_pool(bad, progress):
            return self
        for k, i in enumerate(bad):
            if stop is not None and stop():
                self.stopped = True
                return self
            t0 = time.perf_counter()
            lu, fu = self.I.factor_nudged(float(self.f[i]), NUDGE)
            X = lu.solve(self.Bc)
            del lu
            self.t_factor.append(time.perf_counter() - t0)
            if fu != float(self.f[i]):
                self.nudged.append((float(self.f[i]), fu))
            s = (2 * np.pi * fu / self.I.air.c) ** 2
            self.eta[i] = float(self._eta(X, np.full(self.nt, s), np.tile(self.theta(fu), (self.nt, 1))).max())
            self.direct[i] = (X, fu)
            if progress is not None:
                progress(k + 1, len(bad), float(self.f[i]), float(self.t_factor[-1]))
        return self

    def field(self):
        """(Vf real, Yf complex) as Reduced.field; a directly solved frequency's complex x enters as two real columns
        (its real and imaginary parts), so Vf stays float64."""
        rho = self.I.air.rho
        r = self.V.shape[1]
        extra = sorted(self.direct)
        cols = [self.V]
        for i in extra:
            X = self.direct[i][0]
            cols += [X.real, X.imag]
        Vf = np.hstack(cols) if extra else self.V
        Yf = np.zeros((len(self.f), Vf.shape[1], self.nt), complex)
        for i in range(len(self.f)):
            w = -1j * 2 * np.pi * self.f_used(i) * rho
            if i in self.direct:
                j = r + extra.index(i) * 2 * self.nt
                Yf[i, j:j + self.nt] = w * np.eye(self.nt)
                Yf[i, j + self.nt:j + 2 * self.nt] = 1j * w * np.eye(self.nt)
            else:
                Yf[i, :r] = w * self.Y[i]
        return Vf, Yf

    def summary(self) -> dict:
        return dict(super().summary(), lossy=True, terms=[lab for lab, _A, _t in self.terms])
