"""Passive radiators: a moving mass on a suspension with no motor, pushed by the pressure difference across it.

    0 = (Rmp + jw Mmp + 1/(jw Cmp)) u + Sp (p_front - p_rear)

Mmp is the datasheet's moving mass (with its air load, as a driver's Mms) plus the tuning mass (disks or added
grams). In Tier 1 a PR is a surface between two spaces like a driver's (definition kind "passive_radiator"); the
network element is engine.network.Network.add_passive_radiator.

Closed forms (Tier 0, the tool's "target fb"): fp = 1 / 2 pi sqrt(Mmp Cmp) (the PR alone); with n PRs on a box of
volume V, fb = (1 / 2 pi) sqrt((1/Map)(1/Cap + 1/Cab)), Map = Mmp / (n Sp^2), Cap = n Cmp Sp^2, Cab = V / rho c^2."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from importlib import resources

import numpy as np

from .medium import AIR, Air


@dataclass
class PassiveRadiator:
    name: str
    Sp: float                    # m^2
    Mmp: float                   # kg, without tuning mass, with its air load (datasheet)
    Cmp: float                   # m/N
    Rmp: float                   # kg/s
    Xmech: float | None = None   # m, one way
    disk_mass: float = 0.0       # kg per tuning disk (0: the mass is added freely)
    disks: int = 0               # disks supplied

    @property
    def radius(self) -> float:
        return float(np.sqrt(self.Sp / np.pi))

    def air_mass_one_side(self, air: Air = AIR) -> float:
        return 8 * air.rho * self.radius ** 3 / 3

    def mass(self, added: float = 0.0) -> float:
        return self.Mmp + added

    def fp(self, added: float = 0.0) -> float:
        return float(1 / (2 * np.pi * np.sqrt(self.mass(added) * self.Cmp)))

    def Qmp(self, added: float = 0.0) -> float:
        return float(2 * np.pi * self.fp(added) * self.mass(added) / self.Rmp)

    def Vap(self, air: Air = AIR) -> float:
        return float(air.rho * air.c ** 2 * self.Cmp * self.Sp ** 2)

    def to_dict(self) -> dict:
        return asdict(self)


def pr_from_entry(entry: dict) -> PassiveRadiator:
    """From a library or definition entry: Sp, Mmp, Cmp and Rmp (or Qmp, or Fp for Cmp)."""
    e = dict(entry)
    Mmp = float(e["Mmp"])
    Cmp = float(e["Cmp"]) if e.get("Cmp") else 1 / ((2 * np.pi * float(e["Fp"])) ** 2 * Mmp)
    if e.get("Rmp"):
        Rmp = float(e["Rmp"])
    else:
        fp = 1 / (2 * np.pi * np.sqrt(Mmp * Cmp))
        Rmp = 2 * np.pi * fp * Mmp / float(e.get("Qmp") or 5.0)
    return PassiveRadiator(e.get("name", "PR"), float(e["Sp"]), Mmp, Cmp, Rmp, e.get("Xmech"),
                           float(e.get("disk_mass") or 0.0), int(e.get("disks") or 0))


def fb_closed_form(pr: PassiveRadiator, V: float, n: int = 1, added: float = 0.0, air: Air = AIR) -> float:
    """Box tuning (Hz) of n equal PRs, each with `added` kg, on a box of V m^3."""
    Map = pr.mass(added) / (n * pr.Sp ** 2)
    Cap, Cab = n * pr.Cmp * pr.Sp ** 2, V / (air.rho * air.c ** 2)
    return float(np.sqrt((1 / Map) * (1 / Cap + 1 / Cab)) / (2 * np.pi))


def added_mass_for(pr: PassiveRadiator, fb: float, V: float, n: int = 1, air: Air = AIR) -> float:
    """Tuning mass (kg per PR) for a box tuning fb; negative when fb is above what the bare PR gives."""
    Cap, Cab = n * pr.Cmp * pr.Sp ** 2, V / (air.rho * air.c ** 2)
    M = n * pr.Sp ** 2 * (1 / Cap + 1 / Cab) / (2 * np.pi * fb) ** 2
    return float(M - pr.Mmp)


def load_pr_entries(user_file=None) -> dict[str, dict]:
    """Passive radiator library entries {name: entry}: the bundled ones, then the user's (entries of the user's
    library file with "type": "passive_radiator")."""
    text = resources.files("solidwaves.engine.data").joinpath("passive_radiators.json").read_text(encoding="utf-8")
    out = {e["name"]: e for e in json.loads(text)}
    if user_file is not None:
        from pathlib import Path
        p = Path(user_file)
        if p.exists():
            try:
                for e in json.loads(p.read_text(encoding="utf-8")):
                    if e.get("type") == "passive_radiator":
                        out[e["name"]] = e
            except (OSError, ValueError):
                pass
    return out
