"""Driver library entries checked before use: missing values and values that do not agree with each other.

entry_problems(entry) lists what keeps an entry out of a simulation, each item with the fields it concerns (the
library marks the entry with the warning sign, the edit page shows those fields red, a run refuses the driver):
  missing      Re, Bl, Mms, Sd, Fs or Qms 0 or absent and not derivable (a DATS export without added mass, an
               incomplete file): Bl and Mms follow from Qes and Vas (complete_entry), so "Bl or Qes missing" names both
  range        values outside what any loudspeaker has: Qms, Qes, Fs, Re, the moving mass per cone area (a unit
               slip: grams for kilograms), Re above the nominal impedance, a negative Le
  inconsistent the entry's derived values against those its file stated ("given": DATS Qes, Qts, Vas, Cms, Zmax;
               WinISD Qes, Qts, Cms, Rms, Vas) beyond 10 %; when changing one field alone would make them all
               agree, that field is named, else every field the values come from. The text says what does not
               agree in one plain sentence; the numbers (the value that fits, the values against the file's) are in
               "tip", for the fields' tooltips (B-357: "it just vomits numbers at the user").
A measured value that replaces a typed one (the library's Import ZMA, Fit Fs, Qms, Qes) drops the stated values that
follow from it (stated_from, B-356): the measurement wins, so they no longer check it.
"""
from __future__ import annotations

import numpy as np

from .medium import STANDARD, Air

REQUIRED = ("Re", "Bl", "Mms", "Sd", "Fs", "Qms")
LABEL = {"Qes": "Qes", "Vas": "Vas", "Re": "Re", "Bl": "Bl", "Mms": "Mms", "Sd": "Sd", "Fs": "Fs", "Qms": "Qms", "Le": "Le", "znom": "Impedance"}
TOL = 0.10
INPUTS = {"Qes": ("Re", "Bl", "Mms", "Fs"), "Qts": ("Re", "Bl", "Mms", "Fs", "Qms"), "Vas": ("Sd", "Mms", "Fs"),
          "Cms": ("Mms", "Fs"), "Rms": ("Mms", "Fs", "Qms"), "Zmax": ("Re", "Bl", "Mms", "Fs", "Qms")}
UNITS = {"Re": ("Ω", 1.0), "Bl": ("T·m", 1.0), "Mms": ("g", 1e3), "Sd": ("cm²", 1e4), "Fs": ("Hz", 1.0),
         "Qms": ("", 1.0), "Vas": ("L", 1e3), "Cms": ("mm/N", 1e3), "Rms": ("kg/s", 1.0), "Zmax": ("Ω", 1.0),
         "Qes": ("", 1.0), "Qts": ("", 1.0)}


def _fmt(k: str, v: float) -> str:
    u, sc = UNITS.get(k, ("", 1.0))
    return f"{v * sc:.3g}{' ' + u if u else ''}"


def derived(p: dict, air: Air = STANDARD) -> dict:
    """Qes, Qts, Vas, Cms, Rms, Zmax from Re, Bl, Mms, Sd, Fs, Qms (all > 0)."""
    ws = 2 * np.pi * p["Fs"]
    Qes = ws * p["Mms"] * p["Re"] / p["Bl"] ** 2
    Cms = 1 / (ws ** 2 * p["Mms"])
    return dict(Qes=Qes, Qts=Qes * p["Qms"] / (Qes + p["Qms"]), Cms=Cms, Rms=ws * p["Mms"] / p["Qms"],
                Vas=air.rho * air.c ** 2 * p["Sd"] ** 2 * Cms, Zmax=p["Re"] * (1 + p["Qms"] / Qes))


def complete_entry(e: dict | None, air: Air = STANDARD, estimate: bool = False) -> tuple[dict, dict]:
    """(entry, {field: tooltip}): Bl and Mms derived where they are missing, Qes and Vas shown where not typed.

    Typed values are those > 0 and not listed in the entry's "derived" (values the library filled in before). Sources of
    Qes: typed, the file's ("given"), the ZMA fit's; of Vas: typed, the file's. Mms includes the air load (T/S, as
    driver.Driver):  Mms = rho c^2 Sd^2 / (Vas ws^2),  Bl = sqrt(ws Mms Re / Qes),  else Mms = Qes Bl^2 / (ws Re).
    Mms and Bl both missing with an FRD: estimated from Sd, Qes and the response level (driver_import.estimate_mms_bl)
    only with estimate=True. The check, the simulation and the element copies do not estimate (up to 71 % off): the
    library form shows that estimate tinted as estimated, and it counts once saved.
    The entry returned lists the filled fields in "derived"; passive radiators come back unchanged."""
    if not e or e.get("type") == "passive_radiator":
        return dict(e or {}), {}
    der = set(e.get("derived") or ())
    v = {}
    for k in ("Re", "Bl", "Mms", "Sd", "Fs", "Qms", "Qes", "Vas"):
        try:
            x = float(e.get(k) or 0.0)
        except (TypeError, ValueError):
            x = 0.0
        if x > 0 and k not in der:
            v[k] = x
    given, fit = e.get("given") or {}, e.get("fit") or {}
    qes, qsrc = (v["Qes"], "Qes") if "Qes" in v else (float(given["Qes"]), "the file's Qes") if given.get("Qes") \
        else (float(fit["Qes"]), "the ZMA fit's Qes") if fit.get("Qes") else (None, "")
    vas, vsrc = (v["Vas"], "Vas") if "Vas" in v else (float(given["Vas"]), "the file's Vas") if given.get("Vas") \
        else (None, "")
    Re, Fs, Sd = v.get("Re"), v.get("Fs"), v.get("Sd")
    ws = 2 * np.pi * Fs if Fs else None
    Mms, Bl, tips = v.get("Mms"), v.get("Bl"), {}
    if Mms is None and vas and Sd and ws:
        Mms = air.rho * air.c ** 2 * Sd ** 2 / (vas * ws ** 2)
        tips["Mms"] = f"Derived from {vsrc}, Sd, Fs"
    if Bl is None and qes and Mms and Re and ws:
        Bl = float(np.sqrt(ws * Mms * Re / qes))
        tips["Bl"] = f"Derived from {qsrc}, " + ("Vas" if "Mms" in tips else "Mms")
    if Mms is None and Bl and qes and Re and ws:
        Mms = qes * Bl ** 2 / (ws * Re)
        tips["Mms"] = f"Derived from {qsrc}, Bl"
    if Mms is None and Bl is None and estimate and qes and Sd and (e.get("frd") or {}).get("f"):
        from .driver_import import estimate_mms_bl
        try:
            r = estimate_mms_bl(dict(e, Sd=Sd, given=dict(given, Qes=qes)))
        except (ValueError, TypeError, ZeroDivisionError, FloatingPointError):
            r = None
        if r:
            Mms, Bl = r["Mms"], r["Bl"]
            tips["Mms"] = tips["Bl"] = "Estimated from Sd, Qes and the 0° response level"
    out = dict(e)
    for k, x in (("Mms", Mms), ("Bl", Bl)):
        if k in tips:
            out[k] = float(x)
    if "Qes" not in v:                                   # shown, not used: the value the entry implies
        if qes:
            out["Qes"], tips["Qes"] = qes, "From " + qsrc.replace("'s Qes", "")
        elif Bl and Mms and Re and ws:
            out["Qes"], tips["Qes"] = ws * Mms * Re / Bl ** 2, "Derived from Re, Bl, Mms, Fs"
    if "Vas" not in v:
        if vas:
            out["Vas"], tips["Vas"] = vas, "From the file"
        elif Mms and Sd and ws:
            out["Vas"], tips["Vas"] = air.rho * air.c ** 2 * Sd ** 2 / (Mms * ws ** 2), "Derived from Mms, Sd, Fs"
    if tips:
        out["derived"] = sorted(tips)
    else:
        out.pop("derived", None)
    return out, tips


def _deviations(p: dict, given: dict) -> dict:
    d = derived(p)
    return {k: d[k] / float(v) - 1 for k, v in given.items() if k in d and v}


def entry_problems(e: dict | None) -> list[dict]:
    """[{fields: [...], text: str}] for a driver entry; [] when it can be simulated (passive radiators: [])."""
    if not e or e.get("type") == "passive_radiator":
        return []
    out = []
    c, tips = complete_entry(e)
    val = {k: float(c.get(k) or 0.0) for k in REQUIRED}
    missing = [k for k in REQUIRED if val[k] <= 0]
    alt = {"Bl": "Qes", "Mms": "Vas"}                    # either one gives the other (complete_entry)
    for k in missing:
        a = alt.get(k)
        if a and not float(c.get(a) or 0.0) > 0:
            out.append(dict(fields=[k, a], text=f"{LABEL[k]} or {a} missing"))
        else:
            out.append(dict(fields=[k], text=f"{LABEL[k]} missing"))
    if float(e.get("Le") or 0.0) < 0:
        out.append(dict(fields=["Le"], text="Le negative"))
    if missing:
        return out
    d = derived(val)
    if not 0.2 <= val["Qms"] <= 100:
        out.append(dict(fields=["Qms"], text=f"Qms {val['Qms']:.3g}: outside 0.2-100"))
    if not 2 <= val["Fs"] <= 25000:
        out.append(dict(fields=["Fs"], text=f"Fs {val['Fs']:.3g} Hz: outside 2 Hz - 25 kHz"))
    if not 0.1 <= val["Re"] <= 200:
        out.append(dict(fields=["Re"], text=f"Re {val['Re']:.3g} Ω: outside 0.1-200 Ω"))
    rho = val["Mms"] / val["Sd"]                         # moving mass per cone area [kg/m²]: 0.3-5 for real drivers
    if not 0.03 <= rho <= 30:
        out.append(dict(fields=["Mms", "Sd"], text=f"Mms {_fmt('Mms', val['Mms'])} on Sd {_fmt('Sd', val['Sd'])}: "
                        f"{rho:.3g} kg/m², no real diaphragm. Check the units."))
    if not 0.03 <= d["Qes"] <= 50:
        out.append(dict(fields=["Re", "Bl", "Mms", "Fs"], text=f"Qes {d['Qes']:.3g} from Re, Bl, Mms, Fs: outside "
                        "0.03-50"))
    zn = float(e.get("znom") or 0.0)
    if zn > 0 and val["Re"] > 1.15 * zn:
        out.append(dict(fields=["Re", "znom"], text=f"Re {val['Re']:.3g} Ω above the nominal impedance {zn:.3g} Ω"))
    given = {k: float(v) for k, v in (e.get("given") or {}).items() if k in INPUTS and v}
    for k in ("Qes", "Vas"):                             # typed in the library: checked as the file's are
        if k not in tips and float(c.get(k) or 0.0) > 0:
            given[k] = float(c[k])
    dev = _deviations(val, given) if given else {}
    bad = {k: x for k, x in dev.items() if abs(x) > TOL}
    if bad:
        culprit = None
        for k in REQUIRED:                               # one field that makes every stated value agree
            best = None
            for fac in np.geomspace(0.02, 50, 3000):
                q = dict(val, **{k: val[k] * fac})
                worst = max(abs(x) for x in _deviations(q, given).values())
                if best is None or worst < best[0]:
                    best = (worst, val[k] * fac)
            if best[0] < TOL / 2 and (culprit is None or best[0] < culprit[1]):
                culprit = (k, best[0], best[1])
        what = ", ".join(f"{k} {_fmt(k, given[k])}" for k in bad)    # the file's own figures: the tooltips
        names = _and(list(bad))
        if culprit:                                      # one slip explains it: the range notes it causes go
            k, _, fit = culprit
            out = [x for x in out if k not in x["fields"] or x["text"].endswith("missing")]
            out.append(dict(fields=[k], text=f"Change {LABEL[k]} to agree with the file's {names}.",
                            tip=f"{LABEL[k]} {_fmt(k, fit)} agrees with the file's {what}."))
        else:
            fields = sorted({f for k in bad for f in INPUTS[k]}, key=REQUIRED.index)
            calc = ", ".join(f"{k} {_fmt(k, derived(val)[k])}" for k in bad)
            out.append(dict(fields=fields, text=f"The file's {names} do{'es' if len(bad) == 1 else ''} not agree with "
                            f"{_and([LABEL[f] for f in fields])}.",
                            tip=f"These values give {calc}. The file states {what}."))
    return out


def problem_fields(problems: list[dict]) -> dict[str, list[str]]:
    """field -> the texts that concern it, for the field's tooltip: a problem's numbers ("tip") where it has them,
    else its text."""
    out: dict[str, list[str]] = {}
    for p in problems:
        for f in p["fields"]:
            out.setdefault(f, []).append(p.get("tip") or p["text"])
    return out


def _and(items: list[str]) -> str:
    """'Qts', 'Qts and Rms', 'Qes, Qts and Rms'."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def stated_from(given: dict, fields) -> list[str]:
    """The stated values of `given` (the file's Qes, Qts, Vas, Cms, Rms, Zmax) that follow from any of `fields`: a
    measured value that replaces a typed one leaves them stale (B-356)."""
    fs = set(fields)
    return [k for k in (given or {}) if k in INPUTS and fs & set(INPUTS[k])]


def summary(problems: list[dict]) -> str:
    """The problems as sentences, without the last full stop: the caller ends the text."""
    return ". ".join(p["text"].rstrip(".") for p in problems)


def refusal(e: dict | None) -> str:
    """Why a driver element is not simulated ("" when it can be): the same text in the setup check (Tier 1) and in
    Tier 0. An element without an entry is refused too."""
    if not isinstance(e, dict) or not e:
        return "no driver data. Pick an entry in the Driver tool."
    probs = entry_problems(e)
    if not probs:
        return ""
    return (f"not simulated. Correct the entry {e.get('name', '')} in the Driver library with Edit. "
            f"{summary(probs)}.")
