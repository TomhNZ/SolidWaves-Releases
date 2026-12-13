"""Ducts, lines and horns as acoustic two-ports (transfer matrices).

Two-port convention:  [p1, U1]^T = T [p2, U2]^T, with U the volume velocity flowing from end 1 to end 2.

Lossy duct (Kirchhoff boundary-layer loss, wide-duct limit, first order in the layer thicknesses):
    Z' = j w rho / S (1 + e_v),   Y' = j w S / (rho c^2) (1 + e_t),
    e_v = (1 - j) dv P / (2 S),   e_t = (gamma - 1) (1 - j) dt P / (2 S),   dv = sqrt(2 nu / w),   dt = dv / sqrt(Pr)
    k = w/c (1 + (e_v + e_t) / 2) = w/c + (1 - j) P / (2 S c) * sqrt(w nu / 2) * (1 + (gamma - 1)/sqrt(Pr))
    Zc = rho c / S (1 + (e_v - e_t) / 2)
The viscous layer sits on the series impedance (the flow), the thermal layer on the shunt (the pressure). With the
characteristic impedance real (KIRCHHOFF_ZC off, before 2.12) a duct short against the wavelength, a port's bore,
gets (e_v + e_t) / 2 on both: 0.74 of its viscous resistance and a thermal conductance it does not have (B-306).

References
  G. Kirchhoff, Pogg. Ann. 134, 1868;  D. H. Keefe, JASA 75(1), 1984 (wide-tube approximation).
  A. G. Webster, Proc. NAS 5, 1919 (horn equation);  D. Mapes-Riordan, JAES 41(6), 1993 (horn two-ports).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .medium import AIR, Air


def kirchhoff_k(f, S, P, air: Air = AIR):
    """Complex wavenumber in a duct of area S and wetted perimeter P with boundary-layer losses."""
    w = 2 * np.pi * np.asarray(f)
    return w / air.c + (1 - 1j) * P / (2 * S * air.c) * air.boundary_layer_factor(f)


KIRCHHOFF_ZC = True              # B-306, 2.12: the lossy duct's characteristic impedance Zc (off: rho c / S, before)


def kirchhoff_zc(f, S, P, air: Air = AIR):
    """Characteristic impedance of a duct with boundary-layer losses: rho c / S (1 + (e_v - e_t) / 2) (module
    docstring)."""
    w = 2 * np.pi * np.asarray(f, float)
    dv = np.sqrt(2 * air.nu / w)
    dt = dv / np.sqrt(air.Pr)
    ev = (1 - 1j) * dv * P / (2 * S)
    et = (air.gamma - 1) * (1 - 1j) * dt * P / (2 * S)
    return air.rho * air.c / S * (1 + (ev - et) / 2)


def cylinder_T(f, L: float, S: float, P: float | None = None, air: Air = AIR):
    """Uniform duct of length L; lossless if P is None."""
    k = air.k(f) if P is None else kirchhoff_k(f, S, P, air)
    Z0 = kirchhoff_zc(f, S, P, air) if (P is not None and KIRCHHOFF_ZC) else air.rho * air.c / S
    return np.array([[np.cos(k * L), 1j * Z0 * np.sin(k * L)],
                     [1j * np.sin(k * L) / Z0, np.cos(k * L)]])


def series_mass_T(f, M: float):
    """Series acoustic mass M [kg/m^4] (e.g. rho * dL / S for an end or entry correction)."""
    return np.array([[1, 1j * 2 * np.pi * f * M], [0, 1]], complex)


def shunt_compliance_T(f, V: float, air: Air = AIR):
    """Shunt compliance of a volume V (V/(rho c^2))."""
    return np.array([[1, 0], [1j * 2 * np.pi * f * V / (air.rho * air.c ** 2), 1]], complex)


@dataclass
class AreaProfile:
    """Piecewise-constant 1D model of a duct, line or horn.

    dx[i], S[i], P[i] are the length, area and wetted perimeter of segment i.  extra_volume[i] is
    volume beside the segment's S dx, a shunt compliance at the segment centre (since block M only a brace's
    solid taken off).  entry_mass is a lumped acoustic mass ahead of the first segment, exit_mass one after
    the last (the end correction where a line opens into a chamber at each end, e.g. a port between two
    chambers).
    """
    dx: np.ndarray
    S: np.ndarray
    P: np.ndarray | None = None
    extra_volume: np.ndarray | None = None
    entry_mass: float = 0.0
    meta: dict = field(default_factory=dict)
    exit_mass: float = 0.0

    def __post_init__(self):
        self.dx = np.asarray(self.dx, float)
        self.S = np.asarray(self.S, float)

    @property
    def length(self) -> float:
        return float(self.dx.sum())

    @property
    def volume_1d(self) -> float:
        return float((self.S * self.dx).sum())

    @property
    def x_mid(self):
        e = np.r_[0, np.cumsum(self.dx)]
        return 0.5 * (e[1:] + e[:-1])


def shunt_volumes(prof: AreaProfile) -> np.ndarray:
    """The volume of each segment's shunt compliance: extra_volume, floored at -S dx so no segment's compliance turns
    negative. Block M (30.11): the area profile holds every line's air itself (extraction.to_profile), so
    extra_volume is zero but where a brace's plate takes its solid off a segment (tier1._brace_losses). Before, it
    held the air the iso-surface profile missed, 5-14 % of a line's volume (B-264), sampled on a lattice per element.
    SOLIDWAVES_T1_CONSERVE=0 restores that profile and its shunt volumes."""
    if prof.extra_volume is None:
        return np.zeros(len(prof.S))
    return np.maximum(np.asarray(prof.extra_volume, float), -np.asarray(prof.S, float) * np.asarray(prof.dx, float))


def profile_T(f, prof: AreaProfile, air: Air = AIR, lossy: bool = True):
    """Cascade of half-segment / shunt / half-segment cells (second-order accurate in dx)."""
    T = series_mass_T(f, prof.entry_mass) if prof.entry_mass else np.eye(2, dtype=complex)
    Y0 = shunt_volumes(prof)
    P = prof.P if (lossy and prof.P is not None) else [None] * len(prof.S)
    for dx, S, Pi, V in zip(prof.dx, prof.S, P, Y0):
        half = cylinder_T(f, dx / 2, S, Pi, air)
        T = T @ half @ shunt_compliance_T(f, V, air) @ half
    if prof.exit_mass:
        T = T @ series_mass_T(f, prof.exit_mass)
    return T


def profile_T_partial(f, prof: AreaProfile, k: int, air: Air = AIR, lossy: bool = True):
    """Transfer matrix from the start of a profile to the centre of segment k (entry mass, cells 0..k-1 and the
    first half of cell k), for the state inside a line, e.g. the volume velocity at its narrowest section."""
    T = series_mass_T(f, prof.entry_mass) if prof.entry_mass else np.eye(2, dtype=complex)
    Y0 = shunt_volumes(prof)
    P = prof.P if (lossy and prof.P is not None) else [None] * len(prof.S)
    for i in range(k):
        half = cylinder_T(f, prof.dx[i] / 2, prof.S[i], P[i], air)
        T = T @ half @ shunt_compliance_T(f, Y0[i], air) @ half
    return T @ cylinder_T(f, prof.dx[k] / 2, prof.S[k], P[k], air)


def _stack(M):
    """(2, 2, n) from cylinder_T -> (n, 2, 2)."""
    return np.moveaxis(np.asarray(M, complex), -1, 0)


def _series_f(f, Z):
    T = np.zeros((len(f), 2, 2), complex)
    T[:, 0, 0] = T[:, 1, 1] = 1
    T[:, 0, 1] = Z
    return T


def _shunt_f(f, Y):
    T = np.zeros((len(f), 2, 2), complex)
    T[:, 0, 0] = T[:, 1, 1] = 1
    T[:, 1, 0] = Y
    return T


def profile_T_f(f, prof: AreaProfile, air: Air = AIR, stuffed=None, stuffing=None, k_stop: int | None = None):
    """profile_T on a whole frequency array at once, shape (n, 2, 2), with optional stuffing: segments where the
    boolean mask `stuffed` is set are stuffed ducts (engine.losses) instead of air with wall losses. With k_stop
    the cascade ends at the centre of segment k_stop (as profile_T_partial)."""
    from .losses import stuffed_duct_T
    f = np.asarray(f, float)
    n = len(f)
    eye = np.broadcast_to(np.eye(2, dtype=complex), (n, 2, 2))
    w = 2 * np.pi * f
    T = _series_f(f, 1j * w * prof.entry_mass) if prof.entry_mass else eye.copy()
    Y0 = shunt_volumes(prof)
    P = prof.P if prof.P is not None else [None] * len(prof.S)
    last = len(prof.S) if k_stop is None else k_stop + 1
    for i in range(last):
        if stuffed is not None and stuffed[i]:
            half = stuffed_duct_T(f, prof.dx[i] / 2, prof.S[i], stuffing, air)
        else:
            half = _stack(cylinder_T(f, prof.dx[i] / 2, prof.S[i], P[i], air))
        if k_stop is not None and i == k_stop:
            return T @ half
        sh = _shunt_f(f, 1j * w * Y0[i] / (air.rho * air.c ** 2)) if Y0[i] else eye
        T = T @ half @ sh @ half
    if prof.exit_mass:
        T = T @ _series_f(f, 1j * w * prof.exit_mass)
    return T


# ---- analytic (lossless) horn segments ---------------------------------------------------
def horn_T(f, L: float, S1: float, S2: float, flare: str = "conical", air: Air = AIR):
    """Exact lossless Webster two-port of a conical or exponential segment from S1 to S2 over L.

    Built from two independent analytic solutions p_a, p_b:  T = M(x1) M(x2)^-1 with
    M(x) = [[p_a, p_b], [U_a, U_b]] and U = -(S / (j w rho)) dp/dx.
    """
    w = 2 * np.pi * f
    k = w / air.c
    if np.isclose(S1, S2):
        return cylinder_T(f, L, S1, None, air)
    if flare == "conical":
        x1 = L / (np.sqrt(S2 / S1) - 1)           # distance of end 1 from the apex (signed)
        x2 = x1 + L
        Sx = lambda x: S1 * (x / x1) ** 2
        sols = [lambda x, s=s: (np.exp(-1j * s * k * x) / x,
                                (-1j * s * k - 1 / x) * np.exp(-1j * s * k * x) / x) for s in (1, -1)]
    elif flare == "exponential":
        m = np.log(S2 / S1) / L
        x1, x2 = 0.0, L
        Sx = lambda x: S1 * np.exp(m * x)
        g = np.sqrt(complex(k ** 2 - m ** 2 / 4))
        sols = [lambda x, s=s: (np.exp((-m / 2 - 1j * s * g) * x),
                                (-m / 2 - 1j * s * g) * np.exp((-m / 2 - 1j * s * g) * x)) for s in (1, -1)]
    else:
        raise ValueError(f"unknown flare {flare!r}")

    def M(x):
        cols = [sol(x) for sol in sols]
        return np.array([[c[0] for c in cols], [-Sx(x) / (1j * w * air.rho) * c[1] for c in cols]])
    return M(x1) @ np.linalg.inv(M(x2))


def infinite_horn_throat_impedance(f, S1: float, flare: str, air: Air = AIR, m: float = 0.0, x1: float = 0.0):
    """Throat impedance of an infinitely long horn (outgoing wave only).

    exponential (flare constant m):  rho c / S1 (sqrt(1 - (m/2k)^2) + j m / 2k)
    conical (throat at distance x1 from apex):  rho c / S1 * jk x1 / (1 + jk x1)
    """
    k = air.k(f)
    if flare == "exponential":
        return air.rho * air.c / S1 * (np.sqrt(1 - (m / (2 * k)) ** 2 + 0j) + 1j * m / (2 * k))
    if flare == "conical":
        return air.rho * air.c / S1 * 1j * k * x1 / (1 + 1j * k * x1)
    raise ValueError(flare)
