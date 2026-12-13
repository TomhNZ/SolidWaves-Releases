"""Properties of the acoustic medium (air) and small helpers shared by every tier.

Conventions used throughout the engine:
  * SI units (m, m^2, m^3, Pa, m^3/s, kg, s).
  * Time dependence e^{+j omega t}.  Outgoing spherical wave: e^{-jkr}/r.
  * Phasor amplitudes are RMS when the drive voltage is given as RMS.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

P_REF = 20e-6  # Pa, reference pressure for dB SPL


@dataclass(frozen=True)
class Air:
    rho: float = 1.2        # density [kg/m^3]
    c: float = 343.0        # speed of sound [m/s]
    nu: float = 1.5e-5      # kinematic viscosity [m^2/s]
    gamma: float = 1.4      # ratio of specific heats
    Pr: float = 0.71        # Prandtl number

    @property
    def Z0(self) -> float:
        """Characteristic impedance rho*c [Pa s/m]."""
        return self.rho * self.c

    def k(self, f):
        return 2 * np.pi * np.asarray(f) / self.c

    def boundary_layer_factor(self, f):
        """sqrt(omega nu / 2) * (1 + (gamma-1)/sqrt(Pr)): viscous + thermal wall loss (Kirchhoff)."""
        w = 2 * np.pi * np.asarray(f)
        return np.sqrt(w * self.nu / 2) * (1 + (self.gamma - 1) / np.sqrt(self.Pr))

    def wall_admittance(self, f):
        """Normalised boundary-layer admittance beta of a rigid wall at grazing plane waves, viscous + thermal."""
        return (1 + 1j) / self.c * self.boundary_layer_factor(f)

    def viscous_layer(self, f):
        """The viscous boundary layer's thickness sqrt(2 nu / omega) [m]."""
        return np.sqrt(2 * self.nu / (2 * np.pi * np.asarray(f, float)))

    def thermal_admittance(self, f):
        """The thermal layer's share of wall_admittance: (1 + j) / c sqrt(omega nu / 2) (gamma - 1) / sqrt(Pr). The
        FEM's walls take it as a normal admittance and the viscous layer on the tangential gradient (fem.Interior)."""
        w = 2 * np.pi * np.asarray(f, float)
        return (1 + 1j) / self.c * np.sqrt(w * self.nu / 2) * (self.gamma - 1) / np.sqrt(self.Pr)


AIR = Air()
STANDARD = Air()


def local_air(T: float = 20.0, altitude: float = 0.0, rh: float = 50.0) -> Air:
    """Air at a temperature [deg C], altitude [m] and relative humidity [%]: speed of sound (331.3 m/s at 0 deg C,
    times sqrt(T / 273.15 K), a small humidity term), density from the barometric pressure and the moist-air gas law,
    viscosity from Sutherland's law."""
    Tk = 273.15 + float(T)
    c = 331.3 * np.sqrt(Tk / 273.15) + 0.0124 * float(rh)
    p = 101325.0 * (1 - 2.25577e-5 * float(altitude)) ** 5.25588
    e = float(rh) / 100 * 610.78 * 10 ** (7.5 * float(T) / (float(T) + 237.3))   # water vapour pressure [Pa]
    rho = (p - 0.378 * e) / (287.05 * Tk)
    mu = 1.458e-6 * Tk ** 1.5 / (Tk + 110.4)
    return Air(rho=float(rho), c=float(c), nu=float(mu / rho))


def set_air(air: Air | None) -> Air:
    """Make `air` the air of every calculation in this process (the module's AIR, the default everywhere; None: the
    standard 1.2 kg/m^3, 343 m/s), and of the background jobs it starts (SOLIDWAVES_AIR)."""
    import os
    a = air or STANDARD
    for k in ("rho", "c", "nu", "gamma", "Pr"):
        object.__setattr__(AIR, k, getattr(a, k))
    if air is None:
        os.environ.pop("SOLIDWAVES_AIR", None)
    else:
        os.environ["SOLIDWAVES_AIR"] = f"{a.rho!r},{a.c!r},{a.nu!r}"
    return AIR


def _air_from_env() -> None:
    import os
    v = os.environ.get("SOLIDWAVES_AIR")
    if v:
        try:
            rho, c, nu = (float(x) for x in v.split(","))
            set_air(Air(rho=rho, c=c, nu=nu))
        except ValueError:
            pass


_air_from_env()


def spl(p):
    """Sound pressure level in dB re 20 uPa of an (RMS) pressure phasor."""
    return 20 * np.log10(np.abs(p) / P_REF)
