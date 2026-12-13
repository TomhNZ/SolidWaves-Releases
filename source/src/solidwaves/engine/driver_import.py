"""Driver data from other programs, as driver library entries (see driver.load_library_entries).

WinISD (.wdr): an INI file with one [Driver] section of key=value lines, every value in SI base units
(Re ohm, Le H, BL T m, Mms kg, Sd m^2, Xmax m, Fs Hz). Files written on a Windows system with a decimal comma
use it in the numbers ("Re=3,47", "Vd=4,58E-6"). The primary parameters Re, Le, BL, Mms, Sd, Fs, Qms are
read; Qes, Qts, Vas, Cms and Rms in the file are derived values, used here only as a consistency check.

Hornresp record (.txt, either export format): Sd, Bl, Cms, Rms, Mmd, Le, Re of the record's driver. Hornresp's Mmd
is "Mms (total moving mass) minus air load" (Hornresp help), the air load being that of a baffled piston on both
sides, 2 x 8 rho a^3 / 3 (rho = 1.205, Hornresp's air); so Mms = Mmd + that, and Fs, Qms follow from Cms, Rms.
A record with several drivers (Nd 2P ...) gives one driver's values; Eg is the record's drive voltage.

DATS (Dayton Audio Test System) impedance exports, "_dats.txt" ("* f(s)= 59.22 Hz" lines) or "_clio.txt" ("Fs 59.22
[Hz]"): the T/S header (0 where DATS did not measure it: no added mass, no piston diameter) and the free-air
impedance curve. Re, Bl, Mms, Fs, Qms are taken as measured, Sd from the piston diameter; Qes, Qts, Vas, Cms, Zmax
are kept as "given" for the consistency check (driver_check); the curve becomes the entry's ZMA, and Le, L2, R2 are
fitted to it with Re held (measured.fit_zma).

Dayton Audio driver data package (read_dayton_zip): the zip as downloaded (FRD/, ZMA/, TEXT/, GRAPH/, README/), its
unpacked folder, or any file of that folder (dayton_package_root: the readme's model in the file's name) is one entry:
the DATS export's T/S as above with the .zma as the ZMA, the 0° FRD as the entry's FRD (2.83 V, 1 m, infinite
baffle), the 15 / 30 / 45° FRDs kept in "frd_off_axis", the readme's type (library type, nominal size, impedance; a
dome: sealed rear) and revision in the source. What a datasheet must add is listed in "not_given" (Xmax, power; Sd
when DATS had no piston diameter); Mms and Bl, which DATS gives only with added mass, are then estimated from Sd, Qes
and the 0° response's level (estimate_mms_bl) and listed in "estimated".

An entry is imported even when values are missing or do not agree with each other; driver_check.entry_problems
lists them (the library marks the entry, a run refuses it).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .driver import Driver
from .medium import Air

WDR_PRIMARY = ("Re", "Le", "BL", "Mms", "Sd", "Fs", "Qms")


def _number(text: str) -> float:
    return float(text.strip().replace(",", "."))


def parse_wdr(text: str) -> dict[str, str]:
    """key -> raw value of the [Driver] section."""
    out, section = {}, None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith((";", "#")):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().lower()
            continue
        if section == "driver" and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    if not out:
        raise ValueError("not a WinISD driver file. The Driver section is missing.")
    return out


def read_wdr(path) -> dict:
    """A WinISD driver file as a library entry (name, T/S parameters in SI, source, extras)."""
    path = Path(path)
    raw = parse_wdr(path.read_text(encoding="utf-8", errors="replace"))
    v = {}
    for k in WDR_PRIMARY:                            # missing or unreadable: 0 (the entry is marked, not refused)
        try:
            v[k] = _number(raw[k]) if raw.get(k) else 0.0
        except ValueError:
            v[k] = 0.0
    brand, model = raw.get("Brand", "").strip(), raw.get("Model", "").strip()
    name = " ".join(x for x in (brand, model) if x) or path.stem
    xmax = _number(raw["Xmax"]) if raw.get("Xmax") else 0.0
    entry = dict(name=name, maker=brand or None, model=model or None, Re=v["Re"], Le=v["Le"], Bl=v["BL"],
                 Mms=v["Mms"], Sd=v["Sd"], Fs=v["Fs"], Qms=v["Qms"], Xmax=xmax or None, source=f"WinISD file {path.name}")
    notes = []
    if v["Le"] == 0:
        notes.append("Le is 0 in the file. No voice-coil inductance is modelled.")
    for k in ("Pe", "Znom"):                        # rated power [W], nominal impedance [ohm]
        if raw.get(k) and _number(raw[k]) > 0:
            entry[k.lower()] = _number(raw[k])
    if raw.get("Dd") and _number(raw["Dd"]) > 0:
        entry["nominal_size"] = f"Dd {_number(raw['Dd']) * 1e3:.0f} mm"
    if notes:
        entry["note"] = " ".join(notes)
    given = {}
    for k in ("Qes", "Qts", "Cms", "Rms", "Vas"):        # WinISD's derived values: the consistency check's reference
        try:
            if raw.get(k) and _number(raw[k]) > 0:
                given[k] = _number(raw[k])
        except ValueError:
            pass
    if given:
        entry["given"] = given
    if min(v["Re"], v["BL"], v["Mms"], v["Sd"], v["Fs"], v["Qms"]) > 0:
        entry["check"] = wdr_check(raw, entry)
    if entry["Sd"] > 0:
        entry["motor"] = motor_estimate(entry["Sd"])
    return entry


def wdr_check(raw: dict, entry: dict) -> dict:
    """Derived values recomputed from the primary ones against the values WinISD stored (relative deviation)."""
    d = Driver(entry["name"], entry["Re"], entry["Le"], entry["Bl"], entry["Mms"], entry["Sd"], entry["Fs"], entry["Qms"])
    air = Air(rho=_number(raw["roo"]), c=_number(raw["c"])) if raw.get("roo") and raw.get("c") else None
    ours = dict(Qes=d.Qes, Qts=d.Qts, Cms=d.Cms, Rms=d.Rms, Vas=d.Vas(air) if air else d.Vas())
    out = {}
    for k, val in ours.items():
        if raw.get(k):
            ref = _number(raw[k])
            if ref:
                out[k] = float(val / ref - 1)
    return out


def read_hornresp_driver(path) -> dict:
    """Library entry from the driver of a Hornresp record file."""
    import numpy as np
    from .hornresp import parse_record
    rec = parse_record(Path(path).read_bytes().decode("latin-1"))
    d = rec["driver"]
    if not all(d.get(k) for k in ("Sd", "Bl", "Cms", "Rms", "Mmd", "Re")):
        raise ValueError(f"{Path(path).name}: the Hornresp record lacks one of Sd, Bl, Cms, Rms, Mmd, Re")
    Sd = d["Sd"] * 1e-4
    a = np.sqrt(Sd / np.pi)
    Mms = d["Mmd"] * 1e-3 + 2 * 8 * 1.205 * a ** 3 / 3
    ws = 1 / np.sqrt(Mms * d["Cms"])
    name = (rec.get("comment") or Path(path).stem).strip()[:60] or Path(path).stem
    return dict(name=name, Re=d["Re"], Le=d.get("Le", 0.0) * 1e-3, Bl=d["Bl"], Mms=float(Mms), Sd=Sd,
                Fs=float(ws / (2 * np.pi)), Qms=float(ws * Mms / d["Rms"]), Xmax=rec["other"].get("Xmax", 0.0) * 1e-3 or None,
                Eg=float(rec["Eg"]) if rec.get("Eg") else None,
                source=f"Hornresp record {Path(path).name}, Mms = Mmd + both sides' air load")


DATS_UNITS = {"mh": 1e-3, "grams": 1e-3, "mm/n": 1e-3, "liters": 1e-3, "mm": 1e-3, "%": 1e-2}
DATS_KEYS = {"pistondiameter": "D", "d": "D", "fs": "Fs", "re": "Re", "zmax": "Zmax", "zm": "Zmax", "qms": "Qms",
             "qes": "Qes", "qts": "Qts", "vas": "Vas", "le": "Le", "l10k": "L10k", "n0": "n0", "spl": "SPL",
             "dbspl": "SPL", "mms": "Mms", "ms": "Mms", "cms": "Cms", "bl": "BL", "kr": "Kr", "xr": "Xr", "ki": "Ki",
             "xi": "Xi"}


def parse_dats(text: str) -> tuple[dict, dict]:
    """The T/S header of a DATS export in SI units (both styles) and its text fields (Manufacturer, Model)."""
    import re
    vals, names = {}, {}
    for line in text.splitlines():
        s = line.strip().lstrip("*").strip()
        if not s or s.lower().startswith(("freq", "this data")):
            continue
        m = re.match(r"(manufacturer|model)\s*:\s*(.*)$", s, re.I)
        if m:
            names[m.group(1).lower()] = m.group(2).strip()
            continue
        if "=" in s:
            key, rest = s.split("=", 1)
        else:
            parts = s.split(None, 1)
            if len(parts) < 2:
                continue
            key, rest = parts
        k = DATS_KEYS.get(re.sub(r"[^a-z0-9]", "", key.lower()))
        m = re.match(r"\s*([-+0-9.eE]+)\s*\[?\s*([A-Za-z/%]*)", rest)
        if not k or not m:
            continue
        try:
            vals[k] = float(m.group(1)) * DATS_UNITS.get(m.group(2).lower(), 1.0)
        except ValueError:
            continue
    return vals, names


def is_dats(text: str) -> bool:
    """A DATS impedance export (either header style)."""
    head = "\n".join(text.splitlines()[:40])
    if "Dayton Audio Test System" in head or "DATS" in head:
        return True
    vals, _ = parse_dats(head)
    return {"Re", "Fs", "Qms"} <= set(vals) and ("Zmax" in vals or "Qes" in vals)


def read_dats(path) -> dict:
    """A DATS export (_dats.txt, _clio.txt) as a library entry: the header's T/S, the impedance curve as the ZMA,
    Le, L2, R2 fitted to it with the measured Re held; 0 where DATS gives nothing."""
    import re
    path = Path(path)
    stem = re.sub(r"[_ -](dats|clio)$", "", path.stem, flags=re.I)
    return dats_entry(path.read_text(encoding="utf-8", errors="replace"), stem, f"DATS export {path.name}")


def dats_entry(text: str, stem: str, source: str, curve=None) -> dict:
    """The library entry of a DATS export's text (read_dats); `curve` (f, ohm, phase) replaces the export's own
    impedance curve (a package's .zma, the same measurement)."""
    from .measured import fit_zma, read_curve, re_from_zma
    vals, names = parse_dats(text)
    maker, model = names.get("manufacturer") or "", names.get("model") or stem
    D = vals.get("D") or 0.0
    entry = dict(name=" ".join(x for x in (maker, model) if x), maker=maker or None, model=model,
                 Re=vals.get("Re") or 0.0, Le=vals.get("Le") or vals.get("L10k") or 0.0, Bl=vals.get("BL") or 0.0,
                 Mms=vals.get("Mms") or 0.0, Sd=float(np.pi * (D / 2) ** 2) if D > 0 else 0.0, Fs=vals.get("Fs") or 0.0,
                 Qms=vals.get("Qms") or 0.0, Xmax=None, source=source, ts_source="measured")
    given = {k: vals[k] for k in ("Qes", "Qts", "Vas", "Cms", "Zmax") if vals.get(k)}
    if given:
        entry["given"] = given
    f = None
    if curve is not None:
        f, ohm, ph = curve
    else:
        try:
            f, ohm, ph = read_curve(text)
        except ValueError:
            f = None
    if f is not None and len(f) >= 20:
        entry["zma"] = dict(f=f.tolist(), ohm=ohm.tolist(), phase=ph.tolist() if ph is not None else None)
        Re = entry["Re"] or re_from_zma(f, ohm, ph, entry["Fs"] or None)
        try:
            r = fit_zma(f, ohm, ph, start=dict(Re=Re, Le=entry["Le"], Fs=entry["Fs"], Qms=entry["Qms"],
                                                Qes=given.get("Qes")), Re=Re)
            entry.update(Le=r["Le"], L2=r["L2"], R2=r["R2"], fit=dict(err_db=r["err_db"], Fs=r["Fs"], Qms=r["Qms"],
                                                                       Qes=r["Qes"], Re=r["Re"]))
            for k in ("Re", "Fs", "Qms"):            # what DATS left at 0 comes from the curve
                if not entry[k]:
                    entry[k] = r[k]
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            pass
    if entry["Sd"] > 0:
        entry["motor"] = motor_estimate(entry["Sd"])
    return entry


# ---- Dayton Audio driver data packages ---------------------------------------------------------------------
DAYTON_README = "dayton audio driver data package"
PACKAGE_MEMBER_MAX = 5_000_000                       # bytes: a text file of a package is about 10 kB
# the readme's type -> the library's type (the first match; "subwoofer" before "woofer")
DAYTON_TYPES = (("subwoofer", "Subwoofer"), ("compression", "Compression driver"), ("ribbon", "Ribbon / AMT"),
                ("amt", "Ribbon / AMT"), ("planar", "Ribbon / AMT"), ("tweeter", "Tweeter"),
                ("full-range", "Full range"), ("full range", "Full range"), ("fullrange", "Full range"),
                ("mid-bass", "Midbass"), ("midbass", "Midbass"), ("midwoofer", "Woofer"), ("mid-woofer", "Woofer"),
                ("midrange", "Midrange"), ("woofer", "Woofer"))


def parse_dayton_readme(text: str) -> dict:
    """Model, type, revision date and the FRD conditions (voltage, distance, near field below) of a Dayton package's
    readme."""
    import re
    out = {}
    for key, pat in (("model", r"^\s*Model\s*:\s*(.+?)\s*$"), ("type", r"^\s*Type\s*:\s*(.+?)\s*$"),
                     ("revision", r"^\s*Revision(?:\s+Date)?\s*:\s*(.+?)\s*$")):
        m = re.search(pat, text, re.I | re.M)
        if m:
            out[key] = m.group(1)
    for key, pat in (("voltage", r"(\d+(?:\.\d+)?)\s*V\s*rms"), ("distance", r"distance of\s*(\d+(?:\.\d+)?)\s*m"),
                     ("nearfield", r"nearfield[^.]*?below\s*(\d+(?:\.\d+)?)\s*Hz")):
        m = re.search(pat, text, re.I)
        if m:
            out[key] = float(m.group(1))
    return out


def dayton_type(text: str) -> tuple[str | None, float | None, float | None]:
    """(library type, nominal size [inch], nominal impedance [ohm]) of a readme's type line, e.g. '6-1/2" Subwoofer
    4 Ohm' -> ("Subwoofer", 6.5, 4.0); None where the line does not say."""
    import re
    low = text.lower()
    kind = next((t for key, t in DAYTON_TYPES if key in low), None)
    size = None
    m = re.match(r"\s*(\d+(?:\.\d+)?)(?:\s*-\s*(\d+)\s*/\s*(\d+))?\s*(?:\"|in\b|inch)", text, re.I)
    if m:
        size = float(m.group(1)) + (float(m.group(2)) / float(m.group(3)) if m.group(2) else 0.0)
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:ohm|Ω)", text, re.I)
    return kind, size, float(m.group(1)) if m else None


def _is_dayton_readme(name: str, text: str) -> bool:
    return "readme" in name.lower() and DAYTON_README in text[:400].lower()


def _package_texts(path: Path, model: str | None = None) -> dict[str, str]:
    """file name -> text of a package's .txt, .zma and .frd files: the zip's members or the folder's files, flat or
    in its FRD/, ZMA/, TEXT/, README/ subfolders, nothing deeper. `model`: of a folder only the files named after
    it and the readmes, unless that leaves no other text file (a package unpacked into Downloads among other files).
    Nothing is unpacked to disk."""
    want = (".txt", ".zma", ".frd")
    out: dict[str, str] = {}
    if path.is_dir():
        ps = sorted({p for pat in ("*", "*/*") for p in path.glob(pat) if p.suffix.lower() in want and p.is_file()})
        if model:
            own = [p for p in ps if model.lower() in p.name.lower() or "readme" in p.name.lower()]
            if any(p.suffix.lower() == ".txt" and "readme" not in p.name.lower() for p in own):
                ps = own
        for p in ps:
            if p.stat().st_size <= PACKAGE_MEMBER_MAX:
                out.setdefault(p.name, p.read_text(encoding="utf-8", errors="replace"))
        return out
    import zipfile
    try:
        z = zipfile.ZipFile(path)
    except zipfile.BadZipFile as ex:
        raise ValueError(f"not a zip file: {ex}") from ex
    with z:
        for i in z.infolist():
            name = i.filename.replace("\\", "/").rsplit("/", 1)[-1]
            if i.is_dir() or name.startswith("._") or "__MACOSX" in i.filename or Path(name).suffix.lower() not in want:
                continue
            if i.file_size <= PACKAGE_MEMBER_MAX:
                out.setdefault(name, z.read(i).decode("utf-8", errors="replace"))
    return out


def _frd_angles(names: list[str], model: str = "") -> dict[str, int]:
    """FRD file name -> its angle [deg]: '<model>@15.frd' (Dayton), else '<model>15.frd' after the model's name or
    the names' common start; a single FRD without an angle is the on-axis one."""
    import os
    import re
    out = {}
    rest = []
    for n in names:
        s = Path(n).stem
        m = re.search(r"@\s*(\d+)$", s)
        if m:
            out[n] = int(m.group(1))
        elif model and s.lower().startswith(model.lower()) and s[len(model):].isdigit():
            out[n] = int(s[len(model):])
        else:
            rest.append(n)
    if len(rest) == 1 and not out:
        out[rest[0]] = 0
    elif len(rest) > 1:
        pre = os.path.commonprefix([Path(n).stem for n in rest])
        for n in rest:
            tail = Path(n).stem[len(pre):]
            if tail.isdigit() and int(tail) <= 180:
                out[n] = int(tail)
    return out


def _package_of(path: Path) -> tuple[Path, str, Path] | None:
    """(folder, model, readme) of the unpacked Dayton package a file belongs to: its folder or the one above holds
    the package's readme (flat or in README/) whose model is in the file's name, or the file is that readme (named
    readme.txt, without the model)."""
    if not path.is_file():
        return None
    for d in (path.parent, path.parent.parent):
        for r in sorted({*d.glob("*readme*.txt"), *d.glob("README/*readme*.txt"), *d.glob("readme/*readme*.txt")}):
            try:
                text = r.read_text(encoding="utf-8", errors="replace")[:2000]
            except OSError:
                continue
            model = parse_dayton_readme(text).get("model", "")
            if _is_dayton_readme(r.name, text) and model and (model.lower() in path.name.lower()
                                                              or r.resolve() == path.resolve()):   # or the readme
                return (r.parent.parent if r.parent.name.lower() == "readme" else r.parent), model, r
    return None


def dayton_package_root(path) -> Path | None:
    """The folder of the unpacked Dayton package a file belongs to (_package_of), else None."""
    pkg = _package_of(Path(path))
    return pkg[0] if pkg else None


def driver_source(path) -> Path:
    """What an import reads for this path: a zip or a folder as it is; a file of an unpacked Dayton package: that
    package's readme (one per package: several files of it are one import, two packages unpacked into one folder
    two); else the file itself."""
    path = Path(path)
    if path.is_dir() or path.suffix.lower() == ".zip":
        return path
    pkg = _package_of(path)
    return pkg[2] if pkg else path


def read_dayton_zip(path, model: str | None = None) -> dict:
    """A Dayton Audio driver data package, the zip as downloaded or its folder, as one library entry: the DATS
    header (either style; 0 = not measured) as the T/S, the .zma as the ZMA (Le, L2, R2 fitted with Re held), the 0°
    FRD as the entry's FRD (infinite baffle, the readme's 2.83 V / 1 m), the off-axis FRDs kept in "frd_off_axis"
    {angle: curve} (not used yet), the readme's model, type (the library type, nominal size and impedance; a dome:
    Sealed rear) and revision in the source. "not_given": the fields a datasheet must give (Xmax, power; Sd when
    DATS had no piston diameter). Without Mms and Bl (no added-mass measurement) they are estimated from Sd, Qes and
    the 0° response's level once Sd is known (estimate_mms_bl), listed in "estimated". `model`: the package of that
    model when several are unpacked into one folder (their files named after the model)."""
    import re

    from .measured import read_curve
    path = Path(path)
    if not path.exists():
        raise ValueError(f"{path.name}: not found")
    files = _package_texts(path, model)
    readmes = [n for n in files if _is_dayton_readme(n, files[n])]
    models = {n: parse_dayton_readme(files[n]).get("model", "") for n in readmes}
    key = (model or (next(iter(models.values())) if len(readmes) == 1 else "")).lower()
    if key:                                          # this model's files: other drivers' exports, impedances and
        mine = [n for n in readmes if models[n].lower() == key]   # responses in the folder left out (Downloads,
        own = {n: t for n, t in files.items() if key in n.lower() or n in mine}   # two packages in one folder)
        if any(n.lower().endswith(".txt") and n not in readmes and is_dats(t) for n, t in own.items()):
            files = own                              # (none named after the model: a misspelt name, all files)
        readmes = mine or readmes
    readme_name = next(iter(readmes), None) or next((n for n in files if "readme" in n.lower()), None)
    readme = parse_dayton_readme(files[readme_name]) if readme_name else {}
    texts = [n for n in files if n.lower().endswith(".txt") and n != readme_name]
    dats = next((n for n in texts if re.search(r"_dats\.txt$", n, re.I)), None) or \
        next((n for n in texts if re.search(r"_clio\.txt$", n, re.I)), None) or \
        next((n for n in texts if is_dats(files[n])), None)
    if dats is None:
        raise ValueError(f"{path.name}: no DATS or CLIO export in the package. Expected TEXT/<model>_dats.txt.")
    curve = None
    for n in sorted(x for x in files if x.lower().endswith(".zma")):
        try:
            curve = read_curve(files[n])
            break
        except ValueError:
            continue
    stem = re.sub(r"[_ -](dats|clio)$", "", Path(dats).stem, flags=re.I)
    kind_text = readme.get("type", "")
    src = f"Dayton Audio data package {path.name}" + (f": {kind_text}" if kind_text else "") + \
        (f", revision {readme['revision']}" if readme.get("revision") else "")
    e = dats_entry(files[dats], stem, src, curve=curve)
    _, names = parse_dats(files[dats])
    maker = names.get("manufacturer") or "Dayton Audio"
    model = readme.get("model") or names.get("model") or stem
    e.update(name=f"{maker} {model}", maker=maker, model=model)
    kind, size, znom = dayton_type(kind_text)
    if kind:
        e["type"] = kind.lower()
    if size:
        e["nominal_size"] = f'{size:g}"'
    if znom:
        e["znom"] = znom
    if "dome" in kind_text.lower():                  # a dome (midrange or tweeter): its rear closed in the driver
        e["sealed_rear"] = True
    volt, dist = readme.get("voltage") or 2.83, readme.get("distance") or 1.0
    frds = sorted(n for n in files if n.lower().endswith(".frd"))
    curves = {}
    for n, ang in sorted(_frd_angles(frds, model).items(), key=lambda x: x[1]):
        try:
            f, db, ph = read_curve(files[n])
        except ValueError:
            continue
        curves.setdefault(ang, dict(f=f.tolist(), db=db.tolist(), phase=ph.tolist() if ph is not None else None))
    if 0 in curves:
        e["frd"] = dict(curves.pop(0), condition="baffle", distance=float(dist), voltage=float(volt), transition=300.0)
    if curves:
        e["frd_off_axis"] = {str(a): c for a, c in sorted(curves.items())}
    e["not_given"] = (["Sd"] if not e["Sd"] else []) + ["Xmax", "pe"] + ([] if znom else ["znom"])
    if e["Sd"] > 0 and not e["Mms"] and not e["Bl"]:
        est = estimate_mms_bl(e)
        if est:
            e.update(Mms=est["Mms"], Bl=est["Bl"], estimated=["Mms", "Bl"])
    return e


def estimate_mms_bl(entry: dict, Sd: float | None = None) -> dict | None:
    """Mms and Bl of a driver measured without added mass (DATS Mms, Bl 0: a dome, a sealed-back mid) from Sd, Qes
    (the file's, else the fit's) and the level of its 0° FRD: the T/S model on an infinite baffle with the fitted
    voice coil (measured.baffle_response) set to the FRD's level over 2-8 Fs, below ka = 1. With Fs, Qms and Qes
    fixed the level goes as 1 / sqrt(Mms) (Bl = sqrt(ws Mms Re / Qes)). {Mms, Bl, level_db (the FRD's median in
    the band), band, Qes}; None without an FRD, Sd, Re, Fs, Qms or Qes. The Dayton drivers with a measured Mms
    come out 22 % low (TCP115-8) to 71 % high (RS270-8), Bl -12 to +31 %: the level their near field is spliced at
    (0.15 to 2.5 dB off the T/S on a baffle); RS52FN-8 (Sd 26.4 cm²) 1.56 g, 4.0 T·m."""
    from .measured import baffle_response
    from .medium import AIR
    Sd = float(Sd if Sd is not None else entry.get("Sd") or 0.0)
    frd = entry.get("frd") or {}
    Re, Fs, Qms = (float(entry.get(k) or 0.0) for k in ("Re", "Fs", "Qms"))
    Qes = float((entry.get("given") or {}).get("Qes") or (entry.get("fit") or {}).get("Qes") or 0.0)
    if not (frd.get("f") and Sd > 0 and Re > 0 and Fs > 0 and Qms > 0 and Qes > 0):
        return None
    f, db = np.asarray(frd["f"], float), np.asarray(frd["db"], float)
    a = np.sqrt(Sd / np.pi)
    lo, hi = max(2 * Fs, 20.0), min(8 * Fs, AIR.c / (2 * np.pi * a))
    hi = max(hi, 2 * lo)
    band = (f >= lo) & (f <= hi)
    if band.sum() < 3:
        return None
    ws = 2 * np.pi * Fs
    volt, dist = float(frd.get("voltage") or 2.83), float(frd.get("distance") or 1.0)
    level = float(np.median(db[band]))
    eta = 10 ** ((level + 20 * np.log10(dist) - 10 * np.log10(volt ** 2 / Re) - 112.1) / 10)
    air2 = 2 * 8 * AIR.rho * a ** 3 / 3                 # both sides' air load: Mms is at least that
    Mms = max(AIR.rho * ws * Sd ** 2 / (2 * np.pi * AIR.c * Qes * eta), 1.5 * air2)
    for _ in range(6):                                  # the level goes as 1 / sqrt(Mms): converges in 2-3 steps
        drv = Driver("estimate", Re, float(entry.get("Le") or 0.0), float(np.sqrt(ws * Mms * Re / Qes)), Mms, Sd, Fs,
                     Qms, L2=entry.get("L2") or None, R2=entry.get("R2") or None)
        sim = 20 * np.log10(np.abs(baffle_response(drv, f[band], dist, volt)) / 20e-6)
        off = float(np.median(db[band] - sim))
        Mms = max(Mms * 10 ** (-off / 10), 1.5 * air2)
        if abs(off) < 0.005:
            break
    return dict(Mms=float(Mms), Bl=float(np.sqrt(ws * Mms * Re / Qes)), level_db=level, band=(float(lo), float(hi)),
                Qes=Qes)


def import_driver_file(path) -> dict:
    """Library entry from a driver file of another program: WinISD .wdr; .txt: a DATS export (_dats / _clio) or a
    Hornresp record, by its content; a Dayton Audio package: the .zip, its folder or any file in the unpacked
    folder (read_dayton_zip)."""
    path = Path(path)
    if path.is_dir() or path.suffix.lower() == ".zip":
        return read_dayton_zip(path)
    pkg = _package_of(path)
    if pkg:
        return read_dayton_zip(pkg[0], model=pkg[1])
    if path.suffix.lower() == ".wdr":
        return read_wdr(path)
    if path.suffix.lower() == ".txt":
        text = path.read_text(encoding="utf-8", errors="replace")
        if is_dats(text):
            return read_dats(path)
        return read_hornresp_driver(path)
    raise ValueError(f"{path.suffix} driver files are not supported. Supported: WinISD .wdr, DATS / CLIO .txt, "
                     "Hornresp records .txt, Dayton Audio packages .zip.")


def max_check_deviation(entry: dict) -> float:
    return float(max((abs(x) for x in entry.get("check", {}).values()), default=0.0))



DISH_COEFF = 0.112                                   # V = 0.112 Sd^1.5 (B-033): 37 cones, 4.5-21", 15 % rms


def dish_estimate(Sd: float) -> float:
    """The cone's dish volume (m^3) from its area Sd (m^2): V = 0.112 Sd^1.5 = 0.078 D_eff^3, the air between the
    driver's front plane (flange face) and the cone over the Sd disc. Fitted on 37 woofers (Scan-Speak 3D models,
    Lavoce section drawings; Sd 58-1690 cm^2), 15.5 % rms. Not for flat diaphragms, coaxials or concave dust caps."""
    return float(DISH_COEFF * max(float(Sd), 0.0) ** 1.5)


def dish_volume(params: dict, Sd: float) -> tuple[float, bool]:
    """(volume, estimated) for a driver element: the typed value (0 leaves it out), else the estimate from Sd. A
    diaphragm modelled as a solid ("faces") has its dish in the geometry: 0."""
    if (params.get("surface") or {}).get("method") == "faces":
        return 0.0, False
    v = params.get("dish_volume")
    if v is not None:
        return float(v), False
    return dish_estimate(Sd), True


def motor_estimate(Sd: float) -> dict:
    """A motor proxy sized from the cone area Sd (m^2), for a driver without a mounting depth: magnet diameter
    0.6 x the cone's, height 0.2 x + 10 mm, its face 0.4 x the cone's diameter behind the surface (18": 237 x 89 mm at
    158 mm; 10": 126 x 52 mm at 84 mm). The fixed 140 x 70 mm at 50 mm before was far too small for a 21" (B6)."""
    dc = 2 * np.sqrt(max(Sd, 0.0) / np.pi)
    return dict(enabled=True, diameter=round(float(0.6 * dc), 3), length=round(float(0.2 * dc + 0.01), 3),
                offset=round(float(0.4 * dc), 3))
