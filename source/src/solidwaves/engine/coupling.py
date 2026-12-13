"""Tier 2 system: drivers + interior terminal matrix + exterior terminal matrix (terminal reduction).

The field solvers are run once per frequency for unit volume velocity at each terminal; the driver is
then joined in a small system, so driver or voltage changes re-solve in milliseconds.

For one driver (front face in the exterior, rear face in the interior) and openings j shared by both
domains (ports, mouths), with U_j the volume velocity leaving the box through opening j:
    E                = Ze i + Bl u
    Bl i             = Zm u + Sd (p_front - p_rear)
    p_int,j = p_ext,j                                   (pressure continuity at every opening)
    p_ext = Zext [Sd u, U],  p_int = Zint [Sd u, U]     (terminal order: driver face first, then openings)
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from .driver import Driver


def solve_system(f, Zint, Zext, drv: Driver, E: float, Mm: float):
    """Zint, Zext: (nf, n, n) with terminal 0 = driver face, 1.. = shared openings.

    Returns dict of arrays: i, u, U (nf, n-1), Zin.
    """
    f = np.asarray(f)
    n = Zint.shape[1]
    out = dict(i=np.zeros(len(f), complex), u=np.zeros(len(f), complex), U=np.zeros((len(f), n - 1), complex),
               Zin=np.zeros(len(f), complex))
    for k, (fi, Zi, Ze) in enumerate(zip(f, Zint, Zext)):
        A = np.zeros((n + 1, n + 1), complex)
        b = np.zeros(n + 1, complex)
        A[0, 0], A[0, 1], b[0] = drv.Ze(fi), drv.Bl, E
        dZ = Ze - Zi
        A[1, 0] = drv.Bl
        A[1, 1] = -drv.Zm(fi, Mm) - drv.Sd * dZ[0, 0] * drv.Sd
        A[1, 2:] = -drv.Sd * dZ[0, 1:]
        A[2:, 1] = -dZ[1:, 0] * drv.Sd
        A[2:, 2:] = -dZ[1:, 1:]
        x = np.linalg.solve(A, b)
        out["i"][k], out["u"][k], out["U"][k] = x[0], x[1], x[2:]
        out["Zin"][k] = E / x[0]
    return out


def interpolate_exterior(fb, Z, H, f, positions=None, points=None, c: float = 343.0):
    """Cubic-spline interpolation in log frequency of exterior BEM results computed on a coarse grid.

    The propagation delay from each terminal to each field point is removed before interpolating
    and restored afterwards (smooth magnitude/phase -> accurate splines).
    """
    lf, lt = np.log(fb), np.log(f)
    spline = lambda y: CubicSpline(lf, y.real, axis=0)(lt) + 1j * CubicSpline(lf, y.imag, axis=0)(lt)
    Zi = spline(np.asarray(Z))
    Hi = None
    if H is not None:
        H = np.asarray(H)
        Hi = np.zeros((len(f),) + H.shape[1:], complex)
        for j in range(H.shape[1]):
            r = np.linalg.norm(points - positions[j][:, None], axis=0)
            kb, k = 2 * np.pi * fb / c, 2 * np.pi * f / c
            Hi[:, j] = spline(H[:, j] * np.exp(1j * kb[:, None] * r[None])) * np.exp(-1j * k[:, None] * r[None])
    return Zi, Hi
