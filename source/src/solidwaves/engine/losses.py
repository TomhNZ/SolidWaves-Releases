"""Losses for Tier 1: fibrous stuffing (equivalent fluid), box loss Q per chamber, port loss Q.

Stuffing is a random-fibre model after Tarnow: every fibre is a cylinder of radius r in a medium screened by the other
fibres (Brinkman's self-consistent picture), so viscous drag and heat exchange keep their exact cylinder form where the
boundary layers are thicker than the fibres (always, for TL fibres of 10-50 um below 10 kHz). The rigid-frame
Johnson-Champoux-Allard fluid used before takes the thin-boundary-layer limit there and gives about half the sound
speed reduction measured in stuffed lines (TL1, TL9; test V66). The random-fibre model is closer
(King's mean mode-shift error 1.9 percentage points against 3.9) but still gives about half to two-thirds of the
measured reduction at low density. Parameters come from the packed density and the fibre diameter:

    flow resistivity      law "bies": sigma = 3.18e-9 rho_m^1.53 / d^2 (Bies & Hansen 1980; polyester and glass /
                          mineral wool, the polyester default since 2026-12-01, fitted on every stuffed case)
                          law "garai": sigma = 25.989e-9 rho_m^1.404 / d^2 (Garai & Pompoli 2005; dense polyester)
    porosity              phi = 1 - rho_m / rho_fibre
    fibre length per volume  n = (1 - phi) / (pi r^2)

    viscous   drag per volume  D(w) = 4 pi mu n_v F(Q r),  F(z) = z K1(z) / K0(z) + z^2 / 4  (Spielman & Goren)
              Q^2 = j w / nu + D / mu  (screening by the other fibres, solved self-consistently)
              n_v so that D(0) = sigma: the measured / empirical resistivity sets the drag, the cylinder its frequency
              dependence;  rho(w) = rho0 + D(w) / (j w)
    thermal   heat sink per volume  S(w) = 2 pi n G(Q_t r),  G(z) = z K1(z) / K0(z),  Q_t^2 = j w / alpha + S
              (fibres isothermal: their heat capacity is 10x the air's at these densities)
              K(w) = gamma P0 / (1 + (gamma - 1) g),  g = alpha S / (j w + alpha S)   (g = 1 isothermal, 0 adiabatic)
    limp frame      rho_limp = (rho_t rho_eq - rho0^2) / (rho_t + rho_eq - 2 rho0),  rho_t = rho_m + phi rho0
    equivalent fluid  rho_e = rho_eq = rho / phi (rigid frame, the default) or rho_limp (limp),  K_e = K / phi

A stuffed segment of a line is a uniform duct with k = w sqrt(rho_e / K_e) and Z = sqrt(rho_e K_e) / S; a stuffed
chamber's compliance is V_fill / K_e + (V - V_fill) / (rho0 c^2).

Box loss: a Thiele/Small-style loss Q per chamber, as a constant loss factor on its compliance
(Y = j w C + w C / QB): every resonance the chamber takes part in gets that Q, whatever its frequency.
Port loss: a series resistance w_b M / QP at the port's Helmholtz tuning w_b with its chamber (Thiele/Small QP).

References
  V. Tarnow, "Compressibility of air in fibrous materials", JASA 99(5), 3010-3017, 1996; "Calculation of the dynamic
  air flow resistivity of fiber materials", JASA 102(3), 1680-1688, 1997.
  L. A. Spielman, S. L. Goren, "Model for predicting pressure drop and filtration efficiency in fibrous media",
  Environ. Sci. Technol. 2(4), 279-287, 1968.
  J. F. Allard, N. Atalla, Propagation of Sound in Porous Media, 2nd ed., Wiley 2009 (ch. 5: JCA, fibrous media).
  R. Panneton, "Comments on the limp frame equivalent fluid model for porous media", JASA 122(6), EL217, 2007.
  M. Garai, F. Pompoli, Applied Acoustics 66(12), 1383-1398, 2005.  D. A. Bies, C. H. Hansen, Applied Acoustics
  13, 357-391, 1980.  L. J. S. Bradbury, "The use of fibrous materials in loudspeaker enclosures", JAES 24(5), 1976.
"""
from __future__ import annotations

import os as _os
from dataclasses import dataclass

import numpy as np
from scipy.special import kve

from .medium import AIR, Air

# name -> (fibre density kg/m^3, default fibre diameter m, resistivity law). The user's own materials are added with
# register_materials (the app's materials library); a project keeps each stuffing's fibre density and law too, so it
# opens the same elsewhere.
# Polyester 20 um with Bies & Hansen's resistivity law, since 2026-12-01. Before: 35 um with Garai & Pompoli's law
# from 2026-11-16, 20 um with Garai's law and the limp frame before that. Fitted once over every case with stuffing
# data, on the empty-to-stuffed shift of each feature (docs/bug_reports/batches/2026-12-01_engine_E2_stuffing.md):
# TL1 at three levels and its mode table, TL2, TL3 and TL4. Mean shift error 2.71 points against 4.70
# with 35 um and Garai's law. No diameter with Garai's law fits: a fine fibre moves the modes enough but damps the
# driver peaks away (the law is from dense panels, TL fill at 3-9 g/L is far below its range); a coarse fibre keeps
# the peaks but moves the modes too little. Bies & Hansen's law gives 0.14-0.20 of Garai's resistivity for the same
# fibre, the factor the fit asked for, and the 20 um fibre (Dacron fill, about 4 denier) keeps its heat exchange.
POLYESTER_D_BEFORE = 20e-6                # the default before 2026-11-16 (projects saved before then: migrate_stuffing)
POLYESTER_1116 = (35e-6, "garai")         # the defaults from 2026-11-16 to 2026-12-01 (migrate_stuffing)
BUILTIN = {
    "Polyester fibre": (1380.0, 20e-6, "bies"),
    "Wool": (1310.0, 25e-6, "garai"),
    "Glass / mineral wool": (2500.0, 7e-6, "bies"),
}
MATERIALS = dict(BUILTIN)
ALIASES = {"Polyester fibre (Dacron, polyfill)": "Polyester fibre"}   # names in older projects  # text-rule: not shown
LAWS = {"garai": "Garai-Pompoli", "bies": "Bies-Hansen"}   # flow resistivity laws, by their authors


def register_materials(own: dict) -> None:
    """The user's materials {name: (fibre density kg/m^3, fibre diameter m, law)} next to the built-in ones."""
    MATERIALS.clear()
    MATERIALS.update(BUILTIN)
    MATERIALS.update({k: (float(v[0]), float(v[1]), v[2] if v[2] in LAWS else "garai") for k, v in own.items()
                      if k not in BUILTIN})


FRAMES = ("rigid", "limp")
FRAME_DEFAULT = "rigid"                   # "limp" before 2026-11-16 (docs/engine/stuffing_frame_study.md)


@dataclass
class Stuffing:
    """Fibrous stuffing: packed density [kg/m^3] (= g/L), fibre material and diameter, optional flow resistivity
    [N s m^-4] that overrides the empirical law (it sets the viscous drag; the heat flow follows the fibre count).
    frame: "rigid" (default since 2026-11-16: the fibres are held by the walls and stay put) or "limp" (loose fill: the
    fibres move with the air at low frequency and add their mass). King's stuffed test line keeps its driver resonance
    at 21-22 Hz as the rigid frame does, where the limp frame moves it 13-35 % down (docs/engine/stuffing_frame_study.md).
    In a Tier 1 chamber only the bulk modulus counts, which both frames share."""
    density: float
    material: str = "Polyester fibre"
    diameter: float | None = None
    sigma: float | None = None
    frame: str = FRAME_DEFAULT
    fibre_density: float | None = None    # kg/m^3 of the fibre itself; None: from the material
    law: str | None = None                # "garai" or "bies"; None: from the material

    def __post_init__(self):
        self.material = ALIASES.get(self.material, self.material)
        if self.frame not in FRAMES:
            raise ValueError(f"stuffing frame {self.frame!r}: one of {', '.join(FRAMES)}")

    @classmethod
    def from_dict(cls, d: dict | None) -> "Stuffing | None":
        if not d or not d.get("density"):
            return None
        return cls(float(d["density"]), d.get("material", cls.material), d.get("diameter"), d.get("sigma"),
                   d.get("frame") or FRAME_DEFAULT, fibre_density=d.get("fibre_density"), law=d.get("law"))

    def material_data(self) -> tuple:
        """(fibre density, default diameter, law): the material's, overridden by what the stuffing itself keeps."""
        rho_f, d0, law = MATERIALS.get(self.material, BUILTIN["Polyester fibre"])
        return self.fibre_density or rho_f, d0, self.law or law

    def params(self) -> dict:
        rho_f, d0, law = self.material_data()
        d = self.diameter or d0
        rm = self.density
        sigma = self.sigma or ((25.989e-9 * rm ** 1.404 if law == "garai" else 3.18e-9 * rm ** 1.53) / d ** 2)
        phi = 1 - rm / rho_f
        lam = (d / 2) / (2 * (1 - phi))
        n = (1 - phi) / (np.pi * (d / 2) ** 2)
        return dict(sigma=sigma, phi=phi, Lambda=lam, Lambda_t=2 * lam, rho_m=rm, d=d, n=n)

    def _key(self, f, air: Air) -> tuple:
        return (self.density, self.material_data(), self.diameter, self.sigma, self.frame, air, f.tobytes())

    def fluid(self, f, air: Air = AIR) -> tuple[np.ndarray, np.ndarray]:
        """Equivalent density and bulk modulus (complex, e^{jwt}) of the stuffed space at frequencies f (the random-
        fibre model above; cached, a line asks once per segment)."""
        f = np.atleast_1d(np.asarray(f, float))
        key = self._key(f, air)
        hit = _FLUID_CACHE.get(key)
        if hit is None:
            if len(_FLUID_CACHE) >= 8192:                 # oldest out (a sweep of single frequencies fills it)
                _FLUID_CACHE.pop(next(iter(_FLUID_CACHE)))
            hit = _FLUID_CACHE[key] = self._fluid(f, air)
        return hit[0].copy(), hit[1].copy()

    def _fluid(self, f, air: Air) -> tuple[np.ndarray, np.ndarray]:
        p = self.params()
        w = 2 * np.pi * np.maximum(f, 1e-3)
        rho0, nu, gamma = air.rho, air.nu, air.gamma
        mu, alpha = rho0 * nu, nu / air.Pr
        r, phi, sigma, n = p["d"] / 2, p["phi"], p["sigma"], p["n"]
        # viscous: the fibres' drag in the screened medium, scaled so that its static value is sigma
        n_v = sigma / (4 * np.pi * mu * _drag(r * np.sqrt(sigma / mu)).real)
        D = np.full(w.shape, sigma, complex)
        for _ in range(40):
            D1 = 4 * np.pi * mu * n_v * _drag(r * np.sqrt(1j * w / nu + D / mu))
            done = np.max(np.abs(D1 - D) / np.abs(D1)) < 1e-10
            D = D1
            if done:
                break
        rho = rho0 + D / (1j * w)
        # thermal: heat flow into the (isothermal) fibres, the same screening for the static sink strength
        S0 = 2 * np.pi * n / 3.0
        for _ in range(200):
            S1 = 2 * np.pi * n * _sink(r * np.sqrt(S0)).real
            done = abs(S1 - S0) < 1e-12 * S1
            S0 = S1
            if done:
                break
        S = np.full(w.shape, S0, complex)
        for _ in range(40):
            S1 = 2 * np.pi * n * _sink(r * np.sqrt(1j * w / alpha + S))
            done = np.max(np.abs(S1 - S) / np.abs(S1)) < 1e-10
            S = S1
            if done:
                break
        g = alpha * S / (1j * w + alpha * S)
        P0 = rho0 * air.c ** 2 / gamma
        K = gamma * P0 / (1 + (gamma - 1) * g)
        rho_eq = rho / phi
        if self.frame == "rigid":
            return rho_eq, K / phi
        rho_t = p["rho_m"] + phi * rho0
        rho_e = (rho_t * rho_eq - rho0 ** 2) / (rho_t + rho_eq - 2 * rho0)
        return rho_e, K / phi

    def fluid_jca(self, f, air: Air = AIR) -> tuple[np.ndarray, np.ndarray]:
        """The Johnson-Champoux-Allard fluid SolidWaves used before (fibre lengths Lambda = r / (2 (1 - phi)),
        Lambda' = 2 Lambda): kept for comparison (test V66)."""
        p = self.params()
        w = 2 * np.pi * np.asarray(f, float)
        rho0, eta, gamma, Pr = air.rho, air.rho * air.nu, air.gamma, air.Pr
        P0 = rho0 * air.c ** 2 / gamma
        s, phi, L, Lt = p["sigma"], p["phi"], p["Lambda"], p["Lambda_t"]
        rho = rho0 * (1 + s * phi / (1j * w * rho0) * np.sqrt(1 + 4j * eta * rho0 * w / (s ** 2 * L ** 2 * phi ** 2)))
        K = gamma * P0 / (gamma - (gamma - 1) / (1 + 8 * eta / (1j * Lt ** 2 * Pr * w * rho0)
                                                 * np.sqrt(1 + 1j * rho0 * w * Pr * Lt ** 2 / (16 * eta))))
        rho_eq = rho / phi
        if self.frame == "rigid":
            return rho_eq, K / phi
        rho_t = p["rho_m"] + phi * rho0
        return (rho_t * rho_eq - rho0 ** 2) / (rho_t + rho_eq - 2 * rho0), K / phi


_FLUID_CACHE: dict = {}


def migrate_stuffing(stuffing: dict | None) -> list[str]:
    """A project's stuffing saved with older defaults, to today's, in place. Saved before 2026-11-16 (no "frame" key),
    it relied on the limp frame and takes the rigid one. The stuffing dialog stores the material's default diameter
    and law, so a polyester stuffing with exactly an older default counts as the default: 20 um before 2026-11-16,
    35 um with Garai's law until 2026-12-01. Both take 20 um with Bies & Hansen's law. A typed value equal to an old
    default cannot be told apart. A typed flow resistivity and every other stored value stay. Returns the changes as
    short texts ([] when nothing changed)."""
    if not stuffing or not stuffing.get("density"):
        return []
    out = []
    old = "frame" not in stuffing
    if old:
        stuffing["frame"] = FRAME_DEFAULT
        out.append("frame moving to fixed")
    d, law = stuffing.get("diameter"), stuffing.get("law") or "garai"
    if (ALIASES.get(stuffing.get("material"), stuffing.get("material")) != "Polyester fibre" or stuffing.get("sigma")
            or d is None or law != "garai"):
        return out
    was = POLYESTER_D_BEFORE if old else POLYESTER_1116[0]
    d_new, law_new = BUILTIN["Polyester fibre"][1:]
    if abs(float(d) - was) < 1e-9:
        stuffing["diameter"], stuffing["law"] = d_new, law_new
        if abs(was - d_new) > 1e-9:
            out.append(f"fibre {was * 1e6:.0f} to {d_new * 1e6:.0f} µm")
        out.append(f"resistivity law {LAWS['garai']} to {LAWS[law_new]}")
    return out


def _kratio(z):
    """z K1(z) / K0(z) for complex z (scaled Bessel functions: no overflow)."""
    return z * kve(1, z) / kve(0, z)


def _drag(z):
    """Drag of a fibre in the screened medium per 4 pi mu U and unit length (Spielman & Goren): z K1/K0 + z^2/4."""
    return _kratio(z) + z * z / 4


def _sink(z):
    """Heat flow into an isothermal fibre in the screened medium per 2 pi kappa dT and unit length: z K1/K0."""
    return _kratio(z)


def stuffed_duct_T(f, L: float, S: float, stuff: Stuffing, air: Air = AIR) -> np.ndarray:
    """Transfer matrices (n, 2, 2) of a uniform stuffed duct of length L and area S at frequencies f."""
    rho_e, K_e = stuff.fluid(f, air)
    w = 2 * np.pi * np.asarray(f, float)
    k = w * np.sqrt(rho_e / K_e)
    k = np.where(k.imag > 0, -k, k)                    # the decaying root (e^{j(wt - kx)})
    Z = np.sqrt(rho_e * K_e) / S
    Z = np.where(Z.real < 0, -Z, Z)
    c, s_ = np.cos(k * L), np.sin(k * L)
    T = np.empty((len(w), 2, 2), complex)
    T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1] = c, 1j * Z * s_, 1j * s_ / Z, c
    return T


WALL_THERMAL = True          # B-306, 2.12: a chamber's walls' thermal boundary layer (off: lossless walls, before)


def wall_thermal_admittance(f, area: float, air: Air = AIR) -> np.ndarray:
    """Admittance of the thermal boundary layer on walls of area A under a uniform pressure (a chamber below its first
    mode): A beta_t / (rho c) = (1 + j) (gamma - 1) w dt A / (2 rho c^2), dt = sqrt(2 nu / (w Pr)) (Kirchhoff; Tier 2's
    thermal wall term, fem.Interior). The walls hold the air at their temperature over dt, so the compression is
    isothermal there: a conductance and as much extra compliance. The viscous layer needs flow along the wall: none
    in a chamber's uniform pressure."""
    return area * air.thermal_admittance(f) / (air.rho * air.c)


PORT_END_VISCOUS = _os.environ.get("SOLIDWAVES_PORT_END", "1") != "0"   # B-312, 2.12: the viscous loss where the flow
#                                turns into a port's end. Off (SOLIDWAVES_PORT_END=0): none, as before


def port_end_resistance(f, area: float, rim: float, air: Air = AIR) -> np.ndarray:
    """Series resistance [Pa s/m^3] of the viscous layer where the flow turns into one end of a port, on the panel
    round the opening: Ingard's resistive end correction, the bore's wall loss over one more equivalent radius per
    end. U. Ingard, "On the theory and design of acoustic resonators", JASA 25(6), 1953: a circular hole of radius a in
    a plate of thickness t has the specific resistance 4 Rs (1 + t / 2a) (as Guess, JSV 40, 1975, quotes it), the bore's
    2 Rs t / a and 2 Rs per flanged end, which is the bore's loss over the length a.
        R = Rs P a / S^2,  Rs = sqrt(w rho mu / 2) = rho w dv / 2,  a = sqrt(S / pi)
    S the opening's area and P its rim. Rs P / S^2 is the viscous series resistance per length of a duct of that
    section (duct.py, Kirchhoff). A round end: 2 Rs / S, Ingard's. A slot or a square takes the equivalent radius of
    its area, as the code's end corrections do (tier0.port_end_correction, tier0.port_mass), and its own rim. Ingard's
    term is derived for a flanged end: a port's end lies in a panel. A port tube standing free inside a box gets the
    same length."""
    w = 2 * np.pi * np.asarray(f, float)
    if not (area > 0 and rim > 0):
        return np.zeros(np.shape(w))
    Rs = air.rho * w * np.sqrt(2 * air.nu / w) / 2
    return Rs * rim * np.sqrt(area / np.pi) / area ** 2


@dataclass
class EndResistance:
    """A series resistance at a terminal that varies with f: R0 (a port's QP, Pa s/m^3) plus the port end terms
    sign * port_end_resistance(f, area, rim) in ends [(sign, area, rim)] (tier2.port_loss_fem)."""
    R0: float = 0.0
    ends: tuple = ()
    air: Air = AIR

    def at(self, f: float) -> float:
        return float(self.R0 + sum(s * float(port_end_resistance(float(f), A, P, self.air)) for s, A, P in self.ends))


def chamber_admittance(f, V: float, stuff: Stuffing | None = None, fill: float = 1.0, QB: float | None = None,
                       air: Air = AIR, wall_area: float = 0.0) -> np.ndarray:
    """Shunt admittance of a chamber of volume V: compliance, the stuffed part (fraction `fill` of the volume) as an
    equivalent fluid, a box loss Q (constant loss factor) if given, and the walls' thermal layer (wall_area: the walls
    without the openings, WALL_THERMAL)."""
    w = 2 * np.pi * np.asarray(f, float)
    if stuff is not None and fill > 0:
        _, K_e = stuff.fluid(f, air)
        C = fill * V / K_e + (1 - fill) * V / (air.rho * air.c ** 2)
    else:
        C = np.full(len(w), V / (air.rho * air.c ** 2), complex)
    Y = 1j * w * C
    if QB:
        Y = Y + w * np.real(C) / QB
    if WALL_THERMAL and wall_area > 0:
        Y = Y + wall_thermal_admittance(f, wall_area, air)
    return Y


def homogenised_fluid(stuff: Stuffing, fill: float, f, air: Air = AIR) -> tuple[np.ndarray, np.ndarray]:
    """(rho, K) of a space stuffed over the share `fill` of its volume, homogenised: 1 / K = fill / K_e +
    (1 - fill) / (rho0 c^2) (the compliance chamber_admittance gives, exactly) and rho = rho0: the flow takes the open
    part, as Tier 1's chamber assumes (where the fill sits is not given). Before E2b (B-179) 1 / rho = fill / rho_e +
    (1 - fill) / rho0 over the whole space: near 2 rho0 at 50 %, the box's air path twice as heavy, PORTED6's Fb and
    upper peak 1-2.5 % below Tier 1. Tier 2 (fem.Interior) uses it for a partly filled space; fill 1 is the
    stuffing's own fluid."""
    rho_e, K_e = stuff.fluid(f, air)
    fill = float(min(max(fill, 0.0), 1.0))
    if fill >= 1.0:
        return rho_e, K_e
    return np.full(np.shape(rho_e), air.rho, complex), 1 / (fill / K_e + (1 - fill) / (air.rho * air.c ** 2))
