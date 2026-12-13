"""Tier 1: acoustic network solver (nodal analysis) coupling drivers, chambers, lines and radiation.

Unknowns per frequency: the pressure at every acoustic node, the current and cone velocity of every
driver, the volume velocity of every radiator.  Equations:

  * node balance   sum of volume velocities leaving the node = 0
  * driver         E = Ze i + Bl u ;  Bl i = Zm u + Sd (p_front - p_rear)
  * radiators      p_i = sum_j Zrad_ij U_j  (self, mutual and floor-image terms)

A two-port T between nodes a and b enters the balance through its admittance form
    U_a,out = (D p_a - det(T) p_b) / B ,   U_b,out = (-p_a + A p_b) / B.

The same network describes sealed and vented boxes, transmission lines, back-loaded and tapped horns
and passive radiators; only the elements differ.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .driver import Driver
from .medium import AIR, Air
from .radiation import Mirror, Radiator, pressure_at, radiation_matrix


def _per_f(v, grid):
    """A moving mass given per frequency: a float (the same at every f), a callable m(f), or an array on `grid` (the
    model's frequencies; looked up by value, as the network is solved one frequency at a time)."""
    if v is None or np.ndim(v) == 0 and not callable(v):
        return v
    if callable(v):
        return v
    arr = np.asarray(v, float)
    if grid is None or len(grid) != len(arr):
        raise ValueError("a moving mass per frequency needs a frequency grid of the same length")
    look = {float(x): i for i, x in enumerate(np.asarray(grid, float))}
    return lambda f: float(arr[look[float(f)]])


def _mass_at(m, f) -> float:
    return float(m(f)) if callable(m) else float(m)


@dataclass
class _DriverEl:
    driver: Driver
    front: str | None
    rear: str | None
    E: float
    Mm: object                       # kg: a float, or m(f) (Tier 2: Mmd inside the FEM range, design 1.5)
    name: str


@dataclass
class _PassiveEl:
    Sp: float
    Mmp: object                      # kg: a float, or m(f)
    Cmp: float
    Rmp: float
    front: str | None
    rear: str | None
    name: str


@dataclass
class Solution:
    f: float
    p: dict
    U_rad: dict
    i: dict = field(default_factory=dict)
    u: dict = field(default_factory=dict)
    Zin: dict = field(default_factory=dict)


class Network:
    def __init__(self, air: Air = AIR):
        self.air = air
        self.nodes: list[str] = []
        self.shunts: list[tuple[str, Callable]] = []          # node, Y(f)
        self.twoports: list[tuple[str, str, Callable]] = []   # a, b, T(f)
        self.radiators: list[tuple[str, Radiator]] = []
        self.mirrors: tuple[Mirror, ...] = ()
        self.drivers: list[_DriverEl] = []
        self.passives: list[_PassiveEl] = []
        self.couplings: list[tuple[str, list[str], np.ndarray]] = []   # ref node, terminal nodes, X (kg/m^4)

    # ---- building ------------------------------------------------------------------------
    def node(self, name: str) -> str:
        if name not in self.nodes:
            self.nodes.append(name)
        return name

    def add_compliance(self, node: str, V: float):
        a = self.air
        self.shunts.append((self.node(node), lambda f: 1j * 2 * np.pi * f * V / (a.rho * a.c ** 2)))

    def add_shunt(self, node: str, Y: Callable):
        self.shunts.append((self.node(node), Y))

    def add_twoport(self, a: str, b: str, T: Callable):
        self.twoports.append((self.node(a), self.node(b), T))

    def add_series(self, a: str, b: str, Z: Callable):
        self.add_twoport(a, b, lambda f: np.array([[1, Z(f)], [0, 1]], complex))

    def add_mass_coupling(self, ref, nodes: list[str], X):
        """A mass N-port between terminal nodes and a reference node: p_k - p_ref = j w sum_j X_kj U_j, U_j the volume
        velocity from node j through it into ref (a chamber's mutual air masses, B-083). Its flows are unknowns of the
        system, so any X holds, a zero diagonal or a zero matrix (a plain join) included. ref: one node, or one per
        terminal (branches joining a line at their own taps, tier1.junction_couplings)."""
        refs = [self.node(r) for r in ref] if isinstance(ref, (list, tuple)) else self.node(ref)
        self.couplings.append((refs, [self.node(n) for n in nodes], np.asarray(X, float)))

    def add_radiator(self, node: str, rad: Radiator):
        self.radiators.append((self.node(node), rad))

    def set_mirrors(self, *mirrors: Mirror):
        self.mirrors = tuple(mirrors)

    def add_driver(self, drv: Driver, front: str | None, rear: str | None, E: float, Mm=None,
                   name: str = "driver", grid=None):
        """front/rear: node names, or None for a face that sees no pressure (free side, Tier 0 style). Mm: the moving
        mass the network uses (default Mms): a float, a callable Mm(f), or an array on the frequencies `grid`."""
        for n in (front, rear):
            if n is not None:
                self.node(n)
        self.drivers.append(_DriverEl(drv, front, rear, E, drv.Mms if Mm is None else _per_f(Mm, grid), name))

    def add_passive_radiator(self, Sp: float, Mmp, Cmp: float, Rmp: float, front: str | None, rear: str | None,
                             name: str = "PR", grid=None):
        """Mmp: a float, a callable Mmp(f), or an array on the frequencies `grid` (as add_driver's Mm)."""
        for n in (front, rear):
            if n is not None:
                self.node(n)
        self.passives.append(_PassiveEl(Sp, _per_f(Mmp, grid), Cmp, Rmp, front, rear, name))

    # ---- solving -----------------------------------------------------------------------
    def _system(self, f: float):
        """The network matrix A at f, with the unknowns' layout. The drivers' voltages enter only the right-hand
        side (b[row of driver k's current] = E_k): A does not depend on them, so the network is linear in the
        voltages (per-driver unit solutions, solve_units)."""
        w = 2 * np.pi * f
        nN = len(self.nodes)
        idx = {n: i for i, n in enumerate(self.nodes)}
        nD, nP, nR = len(self.drivers), len(self.passives), len(self.radiators)
        # unknown layout: [p (nN) | i, u per driver (2 nD) | u per passive (nP) | U per radiator (nR) | U per mass
        # coupling terminal]
        oD, oP, oR = nN, nN + 2 * nD, nN + 2 * nD + nP
        n = oR + nR + sum(len(nodes) for _, nodes, _ in self.couplings)
        A = np.zeros((n, n), complex)
        for node, Y in self.shunts:
            A[idx[node], idx[node]] += Y(f)
        for a, c, Tf in self.twoports:
            T = Tf(f)
            det = T[0, 0] * T[1, 1] - T[0, 1] * T[1, 0]
            ia, ic = idx[a], idx[c]
            A[ia, ia] += T[1, 1] / T[0, 1]
            A[ia, ic] += -det / T[0, 1]
            A[ic, ia] += -1 / T[0, 1]
            A[ic, ic] += T[0, 0] / T[0, 1]
        for k, d in enumerate(self.drivers):
            ri, ru = oD + 2 * k, oD + 2 * k + 1
            drv = d.driver
            A[ri, ri] = drv.Ze(f)
            A[ri, ru] = drv.Bl
            A[ru, ri] = drv.Bl
            A[ru, ru] = -drv.Zm(f, _mass_at(d.Mm, f))
            if d.front is not None:
                A[ru, idx[d.front]] += -drv.Sd
                A[idx[d.front], ru] += -drv.Sd     # front face pushes Sd u into the front node
            if d.rear is not None:
                A[ru, idx[d.rear]] += drv.Sd
                A[idx[d.rear], ru] += drv.Sd       # and draws Sd u from the rear node
        for k, pr in enumerate(self.passives):
            ru = oP + k
            A[ru, ru] = -(pr.Rmp + 1j * w * _mass_at(pr.Mmp, f) + 1 / (1j * w * pr.Cmp))
            if pr.front is not None:
                A[ru, idx[pr.front]] += -pr.Sp
                A[idx[pr.front], ru] += -pr.Sp
            if pr.rear is not None:
                A[ru, idx[pr.rear]] += pr.Sp
                A[idx[pr.rear], ru] += pr.Sp
        if nR:
            Zr = radiation_matrix([r for _, r in self.radiators], f, self.mirrors, self.air)
            for k, (node, _) in enumerate(self.radiators):
                A[idx[node], oR + k] += 1.0             # radiator volume velocity leaves its node
                A[oR + k, idx[node]] = 1.0
                A[oR + k, oR:oR + nR] = -Zr[k]
        o = oR + nR                                     # mass couplings: their flows after the radiators'
        for ref, nodes, X in self.couplings:
            k = len(nodes)
            refs = ref if isinstance(ref, list) else [ref] * k
            for j, nd in enumerate(nodes):
                A[idx[nd], o + j] += 1.0                # leaves its node ...
                A[idx[refs[j]], o + j] -= 1.0           # ... into its reference node
                A[o + j, idx[nd]] += 1.0
                A[o + j, idx[refs[j]]] -= 1.0
            A[o:o + k, o:o + k] -= 1j * w * X
            o += k
        return A, idx, (oD, oP, oR)

    def _solution(self, f, x, idx, offsets, E) -> Solution:
        oD, oP, oR = offsets
        sol = Solution(f=f, p={nm: x[i] for nm, i in idx.items()},
                       U_rad={r.name: x[oR + k] for k, (_, r) in enumerate(self.radiators)})
        for k, d in enumerate(self.drivers):
            sol.i[d.name] = x[oD + 2 * k]
            sol.u[d.name] = x[oD + 2 * k + 1]
            sol.Zin[d.name] = E[k] / x[oD + 2 * k] if E[k] else np.nan
        for k, pr in enumerate(self.passives):
            sol.u[pr.name] = x[oP + k]
        return sol

    def solve(self, f: float) -> Solution:
        A, idx, off = self._system(f)
        b = np.zeros(A.shape[0], complex)
        E = [d.E for d in self.drivers]
        for k, e in enumerate(E):
            b[off[0] + 2 * k] = e
        return self._solution(f, np.linalg.solve(A, b), idx, off, E)

    def solve_units(self, f: float) -> list[Solution]:
        """One solution per driver, with 1 V on that driver and 0 V on the others (one factorisation, a right-hand
        side per driver). Any set of complex drive voltages V_k (a DSP chain per driver) gives the solution
        sum_k V_k x_k exactly; the currents of solution k are the column k of the terminal admittance Y."""
        A, idx, off = self._system(f)
        nD = len(self.drivers)
        B = np.zeros((A.shape[0], nD), complex)
        for k in range(nD):
            B[off[0] + 2 * k, k] = 1.0
        X = np.linalg.solve(A, B) if nD else np.zeros((A.shape[0], 0), complex)
        return [self._solution(f, X[:, k], idx, off, [1.0 if j == k else 0.0 for j in range(nD)]) for k in range(nD)]

    def sweep(self, freqs) -> list[Solution]:
        return [self.solve(float(fi)) for fi in freqs]

    def pressure(self, sol: Solution, point) -> dict:
        """Far-field pressure contributions of every radiator at a listening point (an 'ear')."""
        rads = [r for _, r in self.radiators]
        return pressure_at(point, rads, [sol.U_rad[r.name] for r in rads], sol.f, self.mirrors, self.air)
