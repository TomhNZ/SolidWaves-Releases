"""Rigid-walled cavity modes of a Tier 2 component (design section 6, item 6): the mode list.

The kept mesh of a component (tier2_field.FemField) is the air the FEM solved, split at the diaphragms: its
closed-cavity eigenpairs K psi = k_N^2 M psi (every terminal rigid, the diaphragms included) are what the N-port's
poles sit on. They are found by shift-invert Lanczos (scipy eigsh) on the same P2 matrices as fem.Interior (a curved
mesh: MeshTet2, isoparametric, as the run), up to FACTOR x the highest FEM frequency.

For each mode:
    f_N = c k_N / (2 pi)
    the spaces it lives in: its energy psi^T M_r psi per space (M_r the mass matrix over the space's tetrahedra)
    its coupling to each terminal: the terminal mean of psi, psi_bar_Nj = (1/A_j) b_j^T psi, normalised so that
        psi has rms 1 over the volume (|psi_bar| = 1 for the uniform mode). It is read from the kept unit-flow
        solutions without the terminal facets: (K - k^2 M) P_j = -j omega rho b_j / A_j, so
        psi_bar_Nj = (k_N^2 - k^2) psi_N^T M P_j / (-j omega rho)        (exact for any solved k)
    a driver split into front and rear is driven by p_front - p_rear: its coupling is |psi_bar_front -
    psi_bar_rear| (a mode with the same mean on both faces does not move the cone).
A mode with a small coupling to every driver is hardly excited; one with a large coupling and inside the FEM range
explains a peak or dip that Tier 1's lumped spaces cannot show.
"""
from __future__ import annotations

import numpy as np

from .tier2_field import ON_MESH

FACTOR = 1.2                     # modes up to this x the highest FEM frequency
N_MAX = 60                       # at most this many modes per component
SPACE_SHARE = 0.15               # a space is named for a mode when it holds at least this share of its energy


def _mats(field):
    from skfem import Basis, BilinearForm, ElementTetP1, ElementTetP2, MeshTet, MeshTet2, asm
    from skfem.helpers import dot, grad
    d = field.data
    m = (MeshTet2 if d.get("curved") else MeshTet)(np.asarray(d["p"], float), np.asarray(d["t"], np.int64))
    e = ElementTetP2() if int(d.get("order", 2)) == 2 else ElementTetP1()
    ib = Basis(m, e, intorder=4)
    K = asm(BilinearForm(lambda u, v, w: dot(grad(u), grad(v))), ib)
    mass = BilinearForm(lambda u, v, w: u * v)
    M = asm(mass, ib)
    Mr = {}
    for r, tets in (d.get("elements") or {}).items():
        tets = np.asarray(tets, np.int64)
        if len(tets):
            Mr[r] = asm(mass, Basis(m, e, intorder=4, elements=tets))
    return K, M, Mr


def cavity_modes(field, terminals, f_top: float, rho: float = 1.2, c: float = 343.0, n_max: int = N_MAX) -> dict:
    """{"modes": [dict(f, spaces {space: share}, coupling {terminal surface: value}, psi (ndof,) float32)], "volume",
    "complete": all modes below FACTOR f_top found (False: the first n_max only), "f_top", "n_max"}. terminals: the
    field's terminal ids in its column order ("Driver 1:front" and "Driver 1:rear" give one coupling, "Driver 1").

    The shift-invert operator (K - sigma M) is factored once, with the ordering of fem.Interior.factor (MMD on A^T +
    A, symmetric mode: little fill for these matrices), and given to eigsh, so a larger mode count costs no new
    factorisation."""
    import scipy.sparse.linalg as spla
    if field.U is None:
        raise ValueError("the FEM field was cleared")
    K, M, Mr = _mats(field)
    V = float(M.sum())                                           # (P2: the mass matrix sums to the volume)
    kmax = 2 * np.pi * FACTOR * float(f_top) / c
    ndof = K.shape[0]
    n = int(min(max(8, 1.6 * V * kmax ** 3 / (6 * np.pi ** 2) + 8), n_max, ndof - 2))
    sig = -(2 * np.pi * 1.0 / c) ** 2
    Kc, Mc = K.tocsc(), M.tocsc()
    lu = spla.splu((Kc - sig * Mc).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                   options=dict(SymmetricMode=True))
    OPinv = spla.LinearOperator(Kc.shape, matvec=lu.solve, dtype=float)
    while True:
        lam, psi = spla.eigsh(Kc, k=n, M=Mc, sigma=sig, which="LM", OPinv=OPinv)
        o = np.argsort(lam)
        lam, psi = lam[o], psi[:, o]
        if lam[-1] > kmax ** 2 or n >= min(n_max, ndof - 2):
            break
        n = min(2 * n, n_max, ndof - 2)
    del lu, OPinv
    complete = bool(lam[-1] > kmax ** 2)
    d = field.data
    f_st = np.asarray(d["f"], float)
    k0 = 0                                                       # the coupling from the lowest kept frequency
    w0 = 2 * np.pi * f_st[k0]
    P0 = np.asarray(field.U[k0]).astype(complex)                 # (ndof, nterm)
    MP = M @ P0
    terms = list(terminals)
    modes = []
    for j in range(len(lam)):
        kn2 = float(max(lam[j], 0.0))
        fn = np.sqrt(kn2) * c / (2 * np.pi)
        if fn < 1.0 or kn2 > kmax ** 2:                          # the uniform mode (the compliance) is not listed
            continue
        x = psi[:, j]
        x = x / np.sqrt(max(float(x @ (M @ x)), 1e-300))         # M-normalised: integral psi^2 = 1
        en = {r: float(x @ (Mm @ x)) for r, Mm in Mr.items()}
        tot = sum(en.values()) or 1.0
        spaces = {r: e / tot for r, e in sorted(en.items(), key=lambda t: -t[1]) if e / tot >= SPACE_SHARE}
        bar = (kn2 - (w0 / c) ** 2) * (x @ MP) / (-1j * w0 * rho) * np.sqrt(V)
        coup = {}
        for i, t in enumerate(terms):
            s, side = (t.rsplit(":", 1) + [None])[:2] if ":" in t else (t, None)
            coup.setdefault(s, 0j)
            coup[s] += -bar[i] if side == "rear" else bar[i]
        modes.append(dict(f=float(fn), spaces=spaces, coupling={s: float(abs(v)) for s, v in coup.items()},
                          psi=(x * np.sqrt(V)).astype(np.float32)))
    return dict(modes=modes, volume=V, complete=complete, f_top=float(FACTOR * f_top), n_max=int(n_max))


def payload(field) -> dict:
    """What cavity_modes needs of a kept field, for a worker process: the mesh, its spaces and the lowest kept
    frequency's unit-flow solutions (one row block of a disk store, read here)."""
    d = field.data
    if field.U is None or d.get("mode") not in ON_MESH:
        raise ValueError("the FEM field was cleared" if field.U is None else "the field was kept at path points only")
    return dict(mode="mesh", p=np.asarray(d["p"]), t=np.asarray(d["t"]), order=int(d.get("order", 2)),
                curved=bool(d.get("curved", False)),
                elements={r: np.asarray(v) for r, v in (d.get("elements") or {}).items()},
                f=np.asarray(d["f"], float)[:1], U=np.asarray(field.U[0])[None])


def worker(q, items, rho: float = 1.2, c: float = 343.0):
    """jobs.modes_job: items [(key, payload, terminals, f_top, name)]; progress "Cavity modes of name, k of n",
    finished({key: cavity_modes result})."""
    try:
        from .tier2_field import FemField
        out = {}
        for i, (key, pl, terms, f_top, name) in enumerate(items):
            q.put(("progress", f"Cavity modes of {name}, {i + 1} of {len(items)}"))
            out[key] = cavity_modes(FemField(pl), terms, f_top, rho, c)
        q.put(("done", out))
    except MemoryError:
        q.put(("error", "out of memory"))
    except Exception as ex:                                      # noqa: BLE001 - reported in the window
        q.put(("error", f"{type(ex).__name__}: {ex}"))
