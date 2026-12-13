"""Electro-dynamic driver (two-faced moving surface) described by Thiele/Small parameters.

Driver equations (e^{jwt}):
    E     = (Re + jw Le) i + Bl u
    Bl i  = Zm u + Sd (p_front - p_rear),      Zm = Rms + jw Mm + 1/(jw Cms)

Which moving mass Mm to use depends on how much air load the acoustic model supplies. A published Mms is measured in
free air and holds the free disk's air load, 8 rho a^3 / 3 for both faces together, half of it per face (B-294):
    Tier 0 (no acoustic loading model)      Mm = Mms
    Tier 1 (front air load from Z_rad)      Mm = Mms - one face's share
    Tier 2 (both air loads from the field)  Mm = Mmd = Mms - 8 rho a^3 / 3
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from importlib import resources

import numpy as np

from .medium import AIR, STANDARD, Air

# How many one-face infinite-baffle air loads m_a = 8 rho a^3 / 3 a published free-air Mms holds (B-294). Each face
# holds half of it: a face whose air load the model supplies takes MMS_AIR_LOADS / 2 m_a off Mms.
# One: the driver is measured unbaffled, and the air load of a thin rigid disk moving broadside in free space, both
# faces together, is the added mass 8 rho a^3 / 3 (Lamb, Hydrodynamics, 6th ed. 1932, sec. 108; the low-frequency limit
# of the free disk's radiation mass, Beranek and Mellow, Acoustics: Sound Fields and Transducers, 2012). A piston in an
# infinite baffle carries that on each face. Until 1.12 the engine took two, the infinite-baffle load of both faces.
# Engine E3 ran both over the suite's 15 cases with the measured sample's own driver data: the mean deviation from
# measured 2.89 % with one, 3.46 % with two (docs/bug_reports/batches/2026-12-01_engine_E3.md).
MMS_AIR_LOADS = 1.0


def held_per_face(m_a: float) -> float:
    """The air load one face of a published Mms holds, MMS_AIR_LOADS / 2 times the face's baffle load m_a."""
    return 0.5 * MMS_AIR_LOADS * m_a


@dataclass
class Driver:
    name: str
    Re: float          # voice-coil DC resistance [ohm]
    Le: float          # voice-coil inductance [H]
    Bl: float          # force factor [T m]
    Mms: float         # moving mass incl. air load [kg]
    Sd: float          # effective piston area [m^2]
    Fs: float          # free-air resonance [Hz]
    Qms: float         # mechanical Q
    Xmax: float | None = None   # linear peak excursion [m]
    source: str = ""
    L2: float | None = None     # voice-coil loss (LR-2 model): inductance [H] in parallel with R2, in series with Le
    R2: float | None = None     # its resistance [ohm]; None: the plain Re + jw Le

    # ---- derived parameters -------------------------------------------------
    @property
    def ws(self) -> float:
        return 2 * np.pi * self.Fs

    @property
    def Cms(self) -> float:
        return 1 / (self.ws ** 2 * self.Mms)

    @property
    def Rms(self) -> float:
        return self.ws * self.Mms / self.Qms

    @property
    def Qes(self) -> float:
        return self.ws * self.Mms * self.Re / self.Bl ** 2

    @property
    def Qts(self) -> float:
        return self.Qes * self.Qms / (self.Qes + self.Qms)

    @property
    def radius(self) -> float:
        return float(np.sqrt(self.Sd / np.pi))

    def Vas(self, air: Air = STANDARD) -> float:
        """Vas in the datasheet's air (standard, as Hornresp) unless another is given."""
        return air.rho * air.c ** 2 * self.Sd ** 2 * self.Cms

    def air_mass_one_side(self, air: Air = AIR) -> float:
        """Low-frequency air load of one side of a baffled piston, 8 rho a^3 / 3."""
        return 8 * air.rho * self.radius ** 3 / 3

    def moving_mass(self, air_sides_modelled: int, air: Air = AIR) -> float:
        """Mms minus the air load the acoustic model already provides (0, 1 or 2 sides)."""
        return self.Mms - air_sides_modelled * held_per_face(self.air_mass_one_side(air))

    # ---- frequency functions ------------------------------------------------
    def Ze(self, f):
        """Blocked electrical impedance: Re + jw Le, plus the LR-2 loss branch jw L2 R2 / (R2 + jw L2) when L2 and R2
        are given (eddy currents in the pole piece: the inductance falls and the resistance rises with frequency, as
        measured voice coils do; the common crossover-tool model)."""
        jw = 1j * 2 * np.pi * np.asarray(f)
        z = self.Re + jw * self.Le
        if self.L2 and self.R2:
            z = z + jw * self.L2 * self.R2 / (self.R2 + jw * self.L2)
        return z

    def Zm(self, f, Mm: float):
        w = 2 * np.pi * np.asarray(f)
        return self.Rms + 1j * w * Mm + 1 / (1j * w * self.Cms)

    # ---- persistence ----------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Driver":
        return cls(**d)


EXTRA_FIELDS = ("motor", "nominal_size", "pe", "znom", "note", "check", "coils")   # not T/S parameters
COILS = {"single": "Single voice coil", "series": "Dual voice coil, in series", "parallel": "Dual voice coil, in parallel"}


def wire_coils(Re: float, Le: float, Bl: float, coils: str = "single") -> tuple[float, float, float]:
    """Effective Re, Le, Bl of a dual-voice-coil driver from the values of one coil (closely coupled coils on
    one former): in series 2 Re, 4 Le, 2 Bl; in parallel Re / 2, Le, Bl. Qes halves either way (both coils
    drive); Mms, Cms, Sd and Vas do not change."""
    if coils == "series":
        return 2 * Re, 4 * Le, 2 * Bl
    if coils == "parallel":
        return Re / 2, Le, Bl
    return Re, Le, Bl


# bundled entries renamed: old name -> new (2.12: no brackets in a name). A project saved with the old name opens with
# the new one and keeps its link to the library (definition._migrate).
RENAMED = {'Generic 15" (example)': "Generic 15 inch", 'Generic 18" (example)': "Generic 18 inch"}   # text-rule: not shown


def library_name(name: str) -> str:
    """The current name of a library entry saved as `name`, a hand-edited copy's suffix kept."""
    for old, new in RENAMED.items():
        if isinstance(name, str) and name.startswith(old):
            return new + name[len(old):]
    return name


def _entries(text: str) -> dict[str, dict]:
    """Driver entries of a library file (passive radiators, "type": "passive_radiator", are left out)."""
    return {d["name"]: d for d in json.loads(text) if d.get("type") != "passive_radiator"}


def load_library_entries(user_file=None) -> dict[str, dict]:
    """Library entries {name: {T/S fields..., motor: {diameter, length, offset}, nominal_size}}.

    The bundled examples come first; a user library file (JSON list in the same format) adds to or
    overrides them by name.
    """
    text = resources.files("solidwaves.engine.data").joinpath("drivers.json").read_text(encoding="utf-8")
    out = _entries(text)
    if user_file is not None:
        from pathlib import Path
        p = Path(user_file)
        if p.exists():
            out.update(_entries(p.read_text(encoding="utf-8")))
    return out


def driver_from_entry(entry: dict) -> Driver:
    """A Driver from a library or definition entry. With "coils" = "series" / "parallel", Re, Le and Bl in the
    entry are those of one coil and are combined for the wiring (wire_coils)."""
    from dataclasses import fields
    if not (float(entry.get("Bl") or 0) > 0 and float(entry.get("Mms") or 0) > 0):
        from .driver_check import complete_entry     # Bl / Mms from Qes, Vas (the library's derived values)
        entry = complete_entry(entry)[0]
    keep = {f.name for f in fields(Driver)}
    d = {k: v for k, v in entry.items() if k in keep}
    coils = entry.get("coils", "single")
    if coils != "single":
        d["Re"], d["Le"], d["Bl"] = wire_coils(d["Re"], d.get("Le", 0.0) or 0.0, d["Bl"], coils)
        if coils == "series" and d.get("L2") and d.get("R2"):   # the loss branch scales as the inductance (x 4)
            d["L2"], d["R2"] = 4 * d["L2"], 4 * d["R2"]
    return Driver.from_dict(d)


LIB_EXTRAS = ("L2", "R2", "frd", "zma", "given", "fit", "ts_source")   # what an element keeps of its entry


def element_driver(entry: dict, old: dict | None = None) -> dict:
    """The driver dict an element keeps from a library entry (as the Driver tool makes it): the T/S values with Bl, Mms
    derived where missing, the measurements; a dual-coil entry keeps the wiring `old` had (series by default)."""
    from .driver_check import complete_entry
    e = complete_entry(entry)[0]
    d = dict(name=entry["name"], **{k: float(e.get(k) or 0.0) for k in ("Re", "Le", "Bl", "Mms", "Sd", "Fs", "Qms")},
             Xmax=e.get("Xmax") or None, source="")
    coils = e.get("coils", "single")
    if coils in ("dual", "series", "parallel"):
        oc = (old or {}).get("coils")
        coils = coils if coils != "dual" else (oc if oc in ("series", "parallel") else "series")
    d["coils"] = coils
    d.update({k: e[k] for k in LIB_EXTRAS if e.get(k)})
    if sealed_default(e):
        d["sealed_rear"] = True
    return d


# the T/S values as the Driver tool holds them: (scale to its unit, decimals); a smaller change cannot show there
SHOWN = {"Re": (1.0, 2), "Le": (1e-3, 3), "Bl": (1.0, 2), "Mms": (1e-3, 2), "Sd": (1e-4, 1), "Fs": (1.0, 2),
         "Qms": (1.0, 2), "Xmax": (1e-3, 2)}


def same_driver(a: dict | None, b: dict | None) -> bool:
    """Two element driver dicts agree: the T/S values as the tool shows them, the voice-coil loss within 1e-6, the
    wiring, the sealed rear, the measurements."""
    if not a or not b:
        return a == b
    for k, (sc, dec) in SHOWN.items():
        if round(float(a.get(k) or 0.0) / sc, dec) != round(float(b.get(k) or 0.0) / sc, dec):
            return False
    for k in ("L2", "R2"):
        x, y = float(a.get(k) or 0.0), float(b.get(k) or 0.0)
        if abs(x - y) > 1e-6 * max(abs(x), abs(y)):
            return False
    if a.get("coils", "single") != b.get("coils", "single") or bool(a.get("sealed_rear")) != bool(b.get("sealed_rear")):
        return False
    return all(a.get(k) == b.get(k) for k in ("frd", "zma"))


def fitted_coil_kept(old: dict | None, new: dict | None) -> bool:
    """B-333: an element's copy `old` carries a fitted voice coil, L2 and R2, that its library entry's copy `new`
    does not match. The project keeps its own driver then. A library entry of the same name on another computer, or
    a built-in entry, must not replace a fit silently."""
    if not old or not new or not (old.get("L2") and old.get("R2")):
        return False
    sc, dec = SHOWN["Le"]
    if round(float(old.get("Le") or 0.0) / sc, dec) != round(float(new.get("Le") or 0.0) / sc, dec):
        return True
    for k in ("L2", "R2"):
        x, y = float(old.get(k) or 0.0), float(new.get(k) or 0.0)
        if abs(x - y) > 1e-6 * max(abs(x), abs(y)):
            return True
    return False


def save_user_entry(user_file, entry: dict) -> None:
    """Add or replace one entry in the user's driver library file."""
    from pathlib import Path
    p = Path(user_file)
    items = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    items = [e for e in items if e["name"] != entry["name"]] + [entry]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(items, indent=2), encoding="utf-8")


def load_library(user_file=None) -> dict[str, Driver]:
    """Drivers from the bundled examples (datasheet values; for testing only) plus the user library."""
    return {n: driver_from_entry(e) for n, e in load_library_entries(user_file).items()}


def remove_user_entry(user_file, name: str) -> bool:
    """Delete one entry from the user's library file; False when it is not there (a bundled entry)."""
    from pathlib import Path
    p = Path(user_file)
    if not p.exists():
        return False
    items = json.loads(p.read_text(encoding="utf-8"))
    keep = [e for e in items if e["name"] != name]
    if len(keep) == len(items):
        return False
    p.write_text(json.dumps(keep, indent=2), encoding="utf-8")
    return True


def user_entry_names(user_file) -> set[str]:
    from pathlib import Path
    p = Path(user_file)
    try:
        return {e["name"] for e in json.loads(p.read_text(encoding="utf-8"))} if p.exists() else set()
    except (OSError, ValueError):
        return set()


DRIVER_TYPES = ("Subwoofer", "Woofer", "Midbass", "Midrange", "Tweeter", "Compression driver", "Full range",
                "Ribbon / AMT", "Passive radiator")
SEALED_TYPES = ("tweeter", "compression driver", "ribbon / amt")   # rear closed in the driver as a rule


def sealed_default(e: dict | None) -> bool:
    """Whether a library entry's driver has its rear closed in the driver (a dome, a sealed-back mid, a compression
    driver): the entry's own setting, else its type as the library shows it (a tweeter, a compression driver, a
    ribbon)."""
    v = (e or {}).get("sealed_rear")
    if v is not None:
        return bool(v)
    return bool(e) and entry_type(e).lower() in SEALED_TYPES


def entry_size_inch(e: dict) -> float | None:
    """Nominal size (inch): the entry's nominal size ('10"', '12 inch', 'Dd 254 mm'), else from Sd (the effective
    cone diameter is about 0.8 of the nominal size)."""
    import re
    ns = str(e.get("nominal_size") or "")
    m = re.search(r"([\d.]+)\s*(\"|in)", ns)
    if m:
        return float(m.group(1))
    m = re.search(r"Dd\s*([\d.]+)\s*mm", ns)
    sd = e.get("Sd") or e.get("Sp")
    d = float(m.group(1)) * 1e-3 if m else (2 * float(np.sqrt(float(sd) / np.pi)) if sd else None)
    if d is None:
        return None
    return round(d / 0.8 / 0.0254 * 2) / 2


def entry_type(e: dict) -> str:
    """The entry's type: as stored, else from its size and Fs (a guess the user can correct)."""
    t = str(e.get("type") or "")
    if t == "passive_radiator":
        return "Passive radiator"
    if t:
        return next((x for x in DRIVER_TYPES if x.lower() == t.lower()), t.capitalize())
    size, fs = entry_size_inch(e) or 0.0, float(e.get("Fs") or 0.0)
    if size >= 10 and fs < 50:
        return "Subwoofer"
    if size >= 6 and fs < 80:
        return "Woofer"
    if fs < 400:
        return "Midrange"
    return "Tweeter"
