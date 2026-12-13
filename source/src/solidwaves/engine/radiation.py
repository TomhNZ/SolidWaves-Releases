"""Radiation for the 1D tier: piston self-impedance, monopole mutual coupling and rigid-plane images.

References
  L. E. Kinsler et al., Fundamentals of Acoustics, 4th ed., ch. 7 (baffled piston).
  L. L. Beranek, T. J. Mellow, Acoustics: Sound Fields and Transducers, 2012, ch. 13 (mutual impedance).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import j1, struve

from .medium import AIR, Air


@dataclass
class Radiator:
    """A radiating opening or face, treated as a piston of area S at a point.

    load = "piston": radiation impedance from the piston model (default);
    load = "none":   the opening sees atmospheric pressure (no radiation load), as in the classical
                     Thiele/Small models; it still radiates into the far field.
    space: the solid angle it radiates into, in units of pi (Hornresp's Ang): 4 full space (default), 2 half
           space (flush in a large baffle or on the floor), 1 a quarter (against a floor and a wall), 0.5 an
           eighth (into a corner). It raises the low-frequency radiation resistance and the pressure it makes
           by 4 / space (the image sources of the walls); use it instead of a floor for that source.
    normal, path (B-148, block 4): a face of an open baffle, both faces of its diaphragm radiating. Seen from the
           other side of its board (behind its outward normal), it radiates from a point displaced by `path` along
           that normal: the path round the board's edge (tier1.dipole_path). Its own front and rear then sum as a
           dipole of that length, for the mutual term and at the ears.
    """
    name: str
    position: np.ndarray        # [m], shape (3,)
    area: float                 # [m^2]
    load: str = "piston"
    space: float = 4.0
    normal: np.ndarray | None = None
    path: float = 0.0

    def __post_init__(self):
        self.position = np.asarray(self.position, float)
        if self.normal is not None:
            n = np.asarray(self.normal, float)
            self.normal = n / np.linalg.norm(n)

    @property
    def dipole(self) -> bool:
        return self.path > 0 and self.normal is not None

    def seen_from(self, x) -> np.ndarray:
        """The point this radiator's sound comes from at x: its position, or for an open baffle's face with x behind
        its plane, the point displaced by its path round the board's edge."""
        if self.dipole and float(self.normal @ (np.asarray(x, float) - self.position)) < 0:
            return self.position + self.normal * self.path
        return self.position

    @property
    def radius(self) -> float:
        return float(np.sqrt(self.area / np.pi))


@dataclass
class Mirror:
    """Rigid infinite plane (floor, wall) modelled by an image source: coordinate `axis` = `value`."""
    axis: int
    value: float

    def image(self, x):
        x = np.array(x, float)
        x[self.axis] = 2 * self.value - x[self.axis]
        return x


@dataclass
class Images:
    """Reflection in several perpendicular planes at once (the corner image of a floor and a wall)."""
    planes: tuple

    @property
    def axis(self):
        return tuple(m.axis for m in self.planes)

    def image(self, x):
        for m in self.planes:
            x = m.image(x)
        return x


def image_sources(mirrors) -> list:
    """Every image of a set of rigid planes: each plane alone and every combination of perpendicular planes (floor
    and wall: 3 images, quarter space; three planes: 7, eighth space). Parallel planes (a room) are not modelled:
    only the first plane on each axis is used."""
    from itertools import combinations
    first = {}
    for m in mirrors:
        first.setdefault(m.axis, m)
    planes = list(first.values())
    out = []
    for n in range(1, len(planes) + 1):
        for c in combinations(planes, n):
            out.append(c[0] if n == 1 else Images(c))
    return out


def piston_self_impedance(a: float, S: float, k, air: Air = AIR, space: float = 4.0):
    """Self radiation impedance [Pa s/m^3] of a piston of radius a radiating into `space` x pi steradians.

    Reactance of the baffled piston (Struve function).  The resistance is the baffled piston's times a weight
    blended from its low-frequency value 2 / space (a point source in that solid angle: 1/2 in full space, 2 in a
    quarter) to 1 at high ka (the piston's own baffle dominates): w = (4 / space + (ka)^2) / (2 + (ka)^2), which
    in full space is the 4 pi -> 2 pi blend (1 + (ka)^2) / (2 + (ka)^2).
    """
    ka = np.asarray(k) * a
    Rb = 1 - j1(2 * ka) / ka
    Xb = struve(1, 2 * ka) / ka
    w = (4.0 / space + ka ** 2) / (2 + ka ** 2)
    return air.rho * air.c / S * (w * Rb + 1j * Xb)


def baffled_piston_impedance(a: float, S: float, k, air: Air = AIR):
    """Rigid circular piston in an infinite baffle (radiation into 2 pi), Pa s/m^3."""
    ka = np.asarray(k) * a
    return air.rho * air.c / S * ((1 - j1(2 * ka) / ka) + 1j * struve(1, 2 * ka) / ka)


def monopole_transfer(d, k, w, air: Air = AIR):
    """Pressure at distance d per unit volume velocity of a monopole: j w rho e^{-jkd} / (4 pi d)."""
    return 1j * w * air.rho * np.exp(-1j * k * d) / (4 * np.pi * d)


def pair_points(ri: Radiator, rj: Radiator):
    """The two points two radiators exchange sound between (B-148). Open baffle faces (Radiator.dipole) on opposite
    sides of a board, one diaphragm's front and rear among them: j displaced along its normal by the mean of their
    paths, so the pair is a dipole of that length. One such face with the other radiator behind its plane: that face
    displaced by its path. Otherwise the positions."""
    pi, pj = ri.position, rj.position
    if ri.dipole and rj.dipole and float(ri.normal @ rj.normal) < 0:
        return pi, pj + rj.normal * 0.5 * (ri.path + rj.path)
    if rj.dipole and float(rj.normal @ (pi - pj)) < 0:
        return pi, pj + rj.normal * rj.path
    if ri.dipole and float(ri.normal @ (pj - pi)) < 0:
        return pi + ri.normal * ri.path, pj
    return pi, pj


def radiation_matrix(radiators: list[Radiator], f: float, mirrors: tuple[Mirror, ...] = (), air: Air = AIR):
    """Coupled radiation impedance matrix Z (p_i = sum_j Z_ij U_j) with self, mutual and image terms. The mutual and
    image terms of a pair come from one pair of points (pair_points), so the transfer is reciprocal."""
    w = 2 * np.pi * f
    k = w / air.c
    n = len(radiators)
    Z = np.zeros((n, n), complex)
    images = image_sources(mirrors)
    G = np.zeros((n, n), complex)                    # the transfer of each pair, its images included
    for i, ri in enumerate(radiators):
        for j in range(i + 1, n):
            qi, qj = pair_points(ri, radiators[j])
            g = monopole_transfer(np.linalg.norm(qi - qj), k, w, air)
            for m in images:
                g += monopole_transfer(np.linalg.norm(qi - m.image(qj)), k, w, air)
            G[i, j] = G[j, i] = g
    for i, ri in enumerate(radiators):
        for j, rj in enumerate(radiators):
            if "none" in (ri.load, rj.load):
                continue
            if i == j:
                # a radiator in a mirror plane (a mouth flush with the floor or a wall): its image is itself, the
                # pair one piston into half the solid angle (Hornresp's baffled mouth), not a coincident monopole
                own = [m for m in images if np.linalg.norm(m.image(ri.position) - ri.position) < 0.5 * ri.radius]
                ims = [m for m in images if m not in own]
                Z[i, j] = piston_self_impedance(ri.radius, ri.area, k, air, ri.space / 2 ** len(own))
                for m in ims:
                    Z[i, j] += monopole_transfer(np.linalg.norm(ri.position - m.image(ri.position)), k, w, air) * 4.0 / ri.space
            else:
                Z[i, j] = G[i, j] * 4.0 / rj.space
    return Z


def pressure_at(point, radiators: list[Radiator], U, f: float, mirrors: tuple[Mirror, ...] = (), air: Air = AIR) -> dict:
    """Pressure contributions at `point` of each radiator with volume velocity U (point-source far field)."""
    w = 2 * np.pi * f
    k = w / air.c
    point = np.asarray(point, float)
    out = {}
    for r, u in zip(radiators, U):
        x = r.seen_from(point)                           # an open baffle's face behind its board: round the edge
        p = u * monopole_transfer(np.linalg.norm(point - x), k, w, air)
        for m in image_sources(mirrors):
            p += u * monopole_transfer(np.linalg.norm(point - m.image(x)), k, w, air)
        out[r.name] = p * 4.0 / r.space
    return out
