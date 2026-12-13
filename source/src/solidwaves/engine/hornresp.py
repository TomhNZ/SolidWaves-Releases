"""Hornresp input records as SolidWaves Tier 1 networks, for direct comparison with Hornresp results.

tapped_horn: tapped horns (Hornresp "TH") from JSON records, optionally with a throat chamber and port (V8).
record_model: Hornresp record files (parse_record), compound horn PH1-PH4 and tapped horns with chambers, built to
reproduce Hornresp 60.60's own results (V20).
Layout, from the Hornresp help ("Tapped Horns"):
  * the horn starts at the closed end S1;
  * one side of the driver enters the horn at S2;
  * the other side enters at the start of the last segment (S3 for three segments, S4 for four);
  * with a throat chamber, the S2 side of the driver feeds the chamber (Vtc), which enters the horn at S2
    through a port (Ap1, Lpt).
Hornresp units are kept in the record (cm, cm^2, cm^3, g, mH) and converted here.

Flare types: "Con" conical, "Exp" exponential, "Par" parabolic (area varying linearly with length,
radius proportional to sqrt(x)).  Segments are built as stepped cylinders (validated in V3).
Radiation: Ang = 2 pi is a rigid piston in an infinite baffle; SPL at 1 m is j w rho U / (Ang r).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .driver import Driver
from .duct import AreaProfile, cylinder_T, profile_T, profile_T_f
from .medium import AIR, Air
from .network import Network
from .radiation import baffled_piston_impedance

CM, CM2, CM3 = 1e-2, 1e-4, 1e-6


@dataclass
class HornrespRecord:
    comment: str
    Ang: float                         # solid angle in multiples of pi (2.0 = half space)
    Eg: float                          # V
    S: list                            # S1..S5 [cm^2]
    L: list                            # L12..L45 [cm]
    flare: list                        # "Con" / "Exp" / "Par" per segment
    Sd: float                          # cm^2
    Bl: float
    Cms: float                         # m/N
    Rms: float                         # N s/m
    Mmd: float                         # g
    Le: float                          # mH
    Re: float
    TH: bool = True
    Rg: float = 0.0
    Vtc: float = 0.0                   # cm^3
    Atc: float = 0.0                   # cm^2
    Ap1: float = 0.0                   # cm^2
    Lpt: float = 0.0                   # cm
    source: str = ""
    notes: dict = field(default_factory=dict)

    @property
    def n_segments(self) -> int:
        return sum(1 for x in self.L if x > 0)

    def driver(self) -> Driver:
        Mmd = self.Mmd * 1e-3
        ws = 1 / np.sqrt(Mmd * self.Cms)
        return Driver(self.comment or "Hornresp driver", Re=self.Re + self.Rg, Le=self.Le * 1e-3, Bl=self.Bl, Mms=Mmd,
                      Sd=self.Sd * CM2, Fs=ws / (2 * np.pi), Qms=ws * Mmd / self.Rms, source="Hornresp record (Mmd)")


def segment_profile(S1: float, S2: float, L: float, flare: str, n: int = 60) -> AreaProfile:
    """Stepped model of one Hornresp segment (areas in cm^2, length in cm)."""
    x = (np.arange(n) + 0.5) / n
    if flare == "Con":
        A = (np.sqrt(S1) + (np.sqrt(S2) - np.sqrt(S1)) * x) ** 2
    elif flare == "Exp":
        A = S1 * (S2 / S1) ** x
    elif flare == "Par":
        A = S1 + (S2 - S1) * x
    else:
        raise ValueError(f"flare {flare!r} not supported")
    return AreaProfile(np.full(n, L * CM / n), A * CM2)


@dataclass
class HornrespModel:
    record: HornrespRecord
    network: Network
    mouth_area: float
    air: Air

    def sweep(self, f) -> dict:
        sols = self.network.sweep(f)
        f = np.asarray(f, float)
        Zm = baffled_piston_impedance(np.sqrt(self.mouth_area / np.pi), self.mouth_area, self.air.k(f), self.air)
        U = np.array([s.p["mouth"] for s in sols]) / Zm
        p = 1j * 2 * np.pi * f * self.air.rho * U / (self.record.Ang * np.pi * 1.0)
        return dict(f=f, Zin=np.array([s.Zin["driver"] for s in sols]), u=np.array([s.u["driver"] for s in sols]),
                    U_mouth=U, p_1m=p)


def tapped_horn(rec: HornrespRecord, n_per_segment: int = 60, air: Air = AIR) -> HornrespModel:
    if not rec.TH:
        raise NotImplementedError("only tapped-horn records are supported so far")
    if rec.Ang != 2.0:
        raise NotImplementedError("only Ang = 2 pi (infinite baffle) radiation is supported so far")
    nseg = rec.n_segments
    if nseg not in (3, 4):
        raise ValueError("a tapped horn needs three or four segments")
    net = Network(air)
    nodes = [f"s{i + 1}" for i in range(nseg)] + ["mouth"]
    for i in range(nseg):
        prof = segment_profile(rec.S[i], rec.S[i + 1], rec.L[i], rec.flare[i], n_per_segment)
        net.add_twoport(nodes[i], nodes[i + 1], lambda f, p=prof: profile_T(f, p, air, lossy=False))
    zm = rec.S[nseg] * CM2
    net.add_shunt("mouth", lambda f: 1 / baffled_piston_impedance(np.sqrt(zm / np.pi), zm, air.k(f), air))
    drv = rec.driver()
    tap_a, tap_b = nodes[1], nodes[nseg - 1]        # S2 and the start of the last segment
    if rec.Vtc > 0:
        net.add_compliance("throat_chamber", rec.Vtc * CM3)
        if rec.Ap1 > 0 and rec.Lpt > 0:
            net.add_twoport("throat_chamber", tap_a, lambda f: cylinder_T(f, rec.Lpt * CM, rec.Ap1 * CM2, None, air))
        else:
            raise NotImplementedError("throat chamber without a port")
        tap_a = "throat_chamber"
    net.add_driver(drv, tap_a, tap_b, rec.Eg, Mm=drv.Mms)
    return HornrespModel(rec, net, zm, air)


FLARES = ("Con", "Exp", "Par", "Cyl")
CONFIGS = ("Nd", "OD", "OD1", "OD2", "OD3", "TH", "TH1", "PH1", "PH2", "PH3", "PH4", "CH", "CH1", "CH2", "CH3",
           "SH1", "SH2", "SH3", "SH4", "ME1", "ME2", "BP4", "BP6", "BP8", "BPA", "BPB", "BPC", "DBR", "ABC", "APR")


def _num(v: str) -> float:
    try:
        return float(v.split()[0])
    except (ValueError, IndexError):
        return 0.0


def parse_record(text: str) -> dict:
    """A Hornresp record file (the "name = value" export of Hornresp 60, or the compact "name=value" export of
    older versions) as a dict:
      Ang (multiples of pi), Eg, Rg, comment;
      segments: [(throat cm^2, mouth cm^2, flare, length cm)] for the main horn S1..S5 (a stepped boundary keeps
        its own throat area S2S / S3S / S4S);
      driver: Sd, Bl, Cms, Rms, Mmd, Le, Re; config ("TH", "PH1", ...) and drivers (its value, e.g. "1", "2P");
      chamber: the fields between the configuration and Pmax in record order, as (name, value) pairs (PH modes:
        S6, flare, S8, flare, S9, flare; others Vrc, Lrc, Ap, Lpt, Vtc, Atc ...);
      semi (Re', Leb, Le, Ke, Rss), fill (Fr1..Fr4, Tal1..Tal4), flags (new format STATUS FLAGS, by name).
    """
    pairs, chamber, section = [], [], ""
    for ln in text.replace("\r", "").split("\n"):
        if ln.startswith("~~~") or ln.strip() == "FILTER":
            break
        if ln.startswith("|"):
            section = ln
        elif "=" in ln:
            k, v = ln.split("=", 1)
            pairs.append((k.strip(), v.strip()))
            if section.startswith("|CHAMBER") and not k.startswith("Acoustic Path") \
                    or section.startswith("|PASSIVE") and k.strip() == "Ap1":   # tapped horns keep Ap1 there
                chamber.append((k.strip(), _num(v)))
    rec = dict(comment="", Ang=2.0, Eg=2.83, Rg=0.0, segments=[], driver={}, config="Nd", drivers="1", chamber=[],
               semi={}, fill={}, flags={}, other={}, stepped=False)
    i, n = 0, len(pairs)
    while i < n:
        k, v = pairs[i]
        if k in ("ID", "Comment"):
            rec["comment" if k == "Comment" else "id"] = v
        elif k == "Ang":
            rec["Ang"] = _num(v)
        elif k in ("Eg", "Rg"):
            rec[k] = _num(v)
        elif k in ("Cir", "Fta"):
            rec["other"][k] = _num(v)
        elif k == "S1":                          # main horn: groups of throat, mouth, flare=length, F
            while i + 3 < n and pairs[i][0].startswith("S") and pairs[i][0] != "Sd":
                (ka, a), (_, b), (fl, L) = pairs[i], pairs[i + 1], pairs[i + 2]
                if ka.endswith("S"):
                    rec["stepped"] = True
                if _num(L) > 0 or _num(a) > 0:
                    rec["segments"].append((_num(a), _num(b), fl, _num(L)))
                i += 4
            continue
        elif k in ("Sd", "Bl", "Cms", "Rms", "Mmd", "Le", "Re") and k not in rec["driver"]:
            rec["driver"][k] = _num(v)
        elif k in CONFIGS and len(rec["driver"]) == 7:
            rec["config"], rec["drivers"] = k, v
            i += 1
            while i < n and pairs[i][0] not in ("Pmax", "Pamp", "Re'", "Fr1", "Comment") \
                    and not pairs[i][0].startswith("Acoustic Path"):
                rec["chamber"].append((pairs[i][0], _num(pairs[i][1])))
                i += 1
            continue
        elif k in ("Re'", "Leb", "Ke", "Rss") or (k == "Le" and "Re'" in rec["semi"]):
            rec["semi"][k] = _num(v)
        elif k[:3] in ("Fr1", "Fr2", "Fr3", "Fr4") or k[:4] in ("Tal1", "Tal2", "Tal3", "Tal4"):
            rec["fill"][k] = _num(v)
        elif k.endswith("Flag"):
            rec["flags"][k] = int(_num(v))
        elif k in ("Pmax", "Xmax", "Path", "Mass", "Added Mass", "Acoustic Path Length"):
            rec["other"][k] = _num(v)
        i += 1
    if chamber:                                  # new format: the chamber section is not next to the driver
        rec["chamber"] = chamber
    return rec


def compound_fields(rec: dict) -> dict:
    """S6/L67, S8/L78, S9/L89 and their flare names from a parsed PH record (lengths in cm, areas in cm^2)."""
    ch = rec["chamber"]
    if len(ch) < 6:
        raise ValueError("a compound horn record needs S6, L67, S8, L78, S9, L89")
    return dict(S6=ch[0][1], f67=ch[1][0], L67=ch[1][1], S8=ch[2][1], f78=ch[3][0], L78=ch[3][1],
                S9=ch[4][1], f89=ch[5][0], L89=ch[5][1])


def load_records(path) -> dict[str, HornrespRecord]:
    """Read a JSON list of records ({"id": ..., <HornrespRecord fields>}) keyed by id."""
    import json
    with open(path, encoding="utf-8") as fh:
        items = json.load(fh)
    return {d.pop("id"): HornrespRecord(**d) for d in items}


# ---- whole records (parse_record dicts): tapped horns and the compound horn system models -----------------------------
HR_AIR = Air(rho=1.205, c=344.0)           # Hornresp's air constants (help, "Air constants")


def _area_at(S1: float, S2: float, L: float, flare: str, x):
    """Area of a Con / Exp / Par / Cyl profile at distance x from its throat (cm^2, cm)."""
    t = np.clip(np.asarray(x, float) / L, 0.0, 1.0) if L > 0 else 0.0
    if flare == "Con":
        return (np.sqrt(S1) + (np.sqrt(S2) - np.sqrt(S1)) * t) ** 2
    if flare == "Exp":
        return S1 * (S2 / S1) ** t
    if flare == "Par":
        return S1 + (S2 - S1) * t
    if flare == "Cyl":
        return np.full_like(np.asarray(t, float), S1) if np.ndim(t) else S1
    raise ValueError(f"flare {flare!r} not supported")


def _piece(S1, S2, L, flare, x0, x1, dx):
    """Stepped cylinders about dx long for the part x0..x1 (cm) of a profile S1 -> S2 over L."""
    if x1 <= x0:
        return None
    n = max(4, int(np.ceil((x1 - x0) / dx)))
    x = x0 + (x1 - x0) * (np.arange(n) + 0.5) / n
    return AreaProfile(np.full(n, (x1 - x0) * CM / n), _area_at(S1, S2, L, flare, x) * CM2)


def mouth_impedance(S: float, Ang: float, k, air: Air = HR_AIR):
    """Hornresp's mouth radiation impedance [Pa s/m^3] for a mouth of area S [m^2] radiating into Ang x pi: the
    mouth and its images form one rigid piston of area S * 2 / Ang in an infinite baffle, and the mouth carries its
    share, Z = (2 / Ang) Z_baffled(S * 2 / Ang). (Found by matching Hornresp 60.60 for Ang = 4, 2, 1 and 0.5,
    within 0.3 % in Ze; for Ang = 2 it is the baffled piston.)"""
    Se = S * 2.0 / Ang
    return baffled_piston_impedance(np.sqrt(Se / np.pi), Se, k, air) * 2.0 / Ang


def composite_driver(d: dict, drivers: str, name: str = "Hornresp driver") -> tuple[Driver, float]:
    """The record's driver(s) as one composite driver (Hornresp models multiple drivers that way): "1", "2P"
    (two in parallel), "2S", "2P 2S" (parallel pairs in series). Returns the driver and its moving mass Mmd [kg]
    (both faces are loaded by the network, so Mm = Mmd)."""
    nP = nS = 1
    for tok in str(drivers).upper().split():
        v = int("".join(ch for ch in tok if ch.isdigit()) or 1)
        if tok.endswith("S"):
            nS = v
        else:
            nP = v                               # "2P" or a plain count: drivers in parallel
    N = nP * nS
    Mmd = d["Mmd"] * 1e-3 * N
    Cms = d["Cms"] / N
    Rms = d["Rms"] * N
    ws = 1 / np.sqrt(Mmd * Cms)
    drv = Driver(name, Re=d["Re"] * nS / nP, Le=d["Le"] * 1e-3 * nS / nP, Bl=d["Bl"] * nS, Mms=Mmd,
                 Sd=d["Sd"] * CM2 * N, Fs=ws / (2 * np.pi), Qms=ws * Mmd / Rms, source=f"Hornresp record, {drivers}")
    return drv, Mmd


@dataclass
class RecordModel:
    """A Hornresp record as an SolidWaves network; sweep() gives what Hornresp's All Chart Data export lists."""
    rec: dict
    network: Network
    mouth_area: float            # m^2
    air: Air
    output: Network | None = None    # Hornresp's lossy Le: the same system with its adjusted Bl, for SPL and Xd

    def sweep(self, f) -> dict:
        f = np.asarray(f, float)
        sols_e = self.network.sweep(f)
        sols = self.output.sweep(f) if self.output is not None else sols_e
        Ang = self.rec["Ang"]
        Zm = mouth_impedance(self.mouth_area, Ang, self.air.k(f), self.air)
        U = np.array([s.p["mouth"] for s in sols]) / Zm
        # Hornresp's "constant directivity sound pressure": the radiated power spread evenly over Ang x pi at 1 m,
        # with the phase of the radiating volume velocity
        p_of = lambda U, Z: np.sqrt(np.real(Z) * np.abs(U) ** 2 * self.air.rho * self.air.c / (Ang * np.pi)) \
            * np.exp(1j * np.angle(1j * U))
        p = p_of(U, Zm)
        if "direct" in self.network.nodes:     # back-loaded horn: + the direct radiator (Hornresp's "Combined")
            Sd = self.network.drivers[0].driver.Sd
            Zd = mouth_impedance(Sd, Ang, self.air.k(f), self.air)
            p = p + p_of(np.array([s.p["direct"] for s in sols]) / Zd, Zd)
        drv = self.network.drivers[0]
        u = np.array([s.u[drv.name] for s in sols])
        Ze = np.array([s.Zin[drv.name] for s in sols_e]) - self.rec.get("Rg", 0.0)   # Hornresp's Ze leaves out Rg
        return dict(f=f, Ze=Ze, u=u, U_mouth=U, p_1m=p,
                    Xd=np.abs(u) * np.sqrt(2) / (2 * np.pi * f))


# compound horn system models: driver sides, end of H6, start and end of H7. n1 = H1/H2 node, n3 = H3/H4 node,
# j56 = H5/H6 node, j67 = H6/H7 node, h7 = throat of H7 where it starts at the driver. Found by matching Hornresp
# 60.60's results for all four (synthetic records, V20); H1 is a closed stub in every model.
PH_TOPOLOGY = {"PH1": ("j56", "n1", "j67", "j67", "n3"),
               "PH2": ("j56", "n3", "j67", "j67", "n1"),
               "PH3": ("j56", "h7", "n3", "h7", "n1"),
               "PH4": ("n3", "h7", "n1", "h7", "j56")}


def _perimeter(walls):
    """Wetted perimeter [m] of a section of area S [m^2]: walls = "circle", or a constant inner width in cm (an
    extrusion: rectangle of that width and height S / width)."""
    if walls == "circle":
        return lambda S: 2 * np.sqrt(np.pi * np.asarray(S))
    w = float(walls) * CM
    return lambda S: 2 * (w + np.asarray(S) / w)


def record_model(rec: dict, dx_cm: float = 1.0, air: Air = HR_AIR, walls=None, stuffing: dict | None = None,
                 lossy_bl: float | None = None) -> RecordModel:
    """SolidWaves network of a parsed Hornresp record (parse_record), see _record_network. lossy_bl: Hornresp's adjusted Bl
    (T m, per driver, as its status bar shows it) for a record with its lossy-Le option on ("Lossy Inductance Model
    Flag"). Hornresp then solves the whole system with that Bl for SPL and Xd, while its Ze keeps the record's Bl
    (B-009: its exports of a compound horn record with the option on and off differ only in SPL and Xd, by the same dB at
    every frequency, and one constant Bl reproduces the difference within 0.001 dB from 10 Hz to 2 kHz). Its
    formula for the adjusted Bl from the driver data is not documented ("derived empirically"), so the value is
    given. None, or the option off: the record's Bl throughout."""
    m = _record_network(rec, dx_cm, air, walls, stuffing)
    if lossy_bl is not None and rec.get("flags", {}).get("Lossy Inductance Model Flag"):
        m.output = _record_network(dict(rec, driver=dict(rec["driver"], Bl=float(lossy_bl))), dx_cm, air, walls,
                                   stuffing).network
    return m


def _record_network(rec: dict, dx_cm: float = 1.0, air: Air = HR_AIR, walls=None, stuffing: dict | None = None
                    ) -> RecordModel:
    """SolidWaves network of a parsed Hornresp record (parse_record). Supported: PH1-PH4 compound horns, TH tapped
    horns with three or four segments and their throat / mouth chambers and ports, and Nd horns (front-loaded with
    a rear chamber, or back-loaded: a transmission line); no filling, no
    semi-inductance model (lossless, as Hornresp by default: "System losses are assumed to be zero unless ...
    absorbent filling ..."). Segments are stepped cylinders about dx_cm long: 1 cm matches Hornresp's results
    within 0.1 dB below 300 Hz (test V20). walls (not in Hornresp): None = lossless; "circle" or a constant inner
    width in cm (extruded cabinets) adds boundary-layer wall losses (Kirchhoff) to every segment, chamber and port.
    stuffing: {main segment number 1-4: engine.losses.Stuffing} fills those segments completely (SolidWaves's fibre
    model, not Hornresp's).

    Compound horn layout (Hornresp loudspeaker wizard system models, see hornresp_modes.md in the references):
    main horn H1..H4 = record segments 1-4 (H1 closed at S1, H4 ends at the mouth S5); branch H5, H6, H7 from
    S6 (L67), S8 (L78), S9 (L89). H5 is closed at S6, H1 at S1. H5 and H6 share one flare (segment 6's):
    S6 -> S8 over L67 + L78, unless they are Cyl (then H5 = S6, H6 = S8, a step between them). H7 runs S8 -> S9
    (Cyl: S9).
      PH1: driver between the H5/H6 node and the H1/H2 node; H6 -> H7 -> H3/H4 node.
      PH2: driver between the H5/H6 node and the H3/H4 node; H6 -> H7 -> H1/H2 node.
      PH3: driver between the H5/H6 node and the throat of H7; H7 -> H1/H2 node; H6 -> H3/H4 node.
      PH4: driver between the H3/H4 node and the throat of H7; H7 -> H5/H6 node; H6 -> H1/H2 node.
    """
    cfg = rec["config"]
    segs = rec["segments"]
    if not segs:
        raise ValueError("the record has no horn segments")
    if rec["Ang"] <= 0:
        raise NotImplementedError("infinite horns (Ang = 0) are not supported")
    net = Network(air)
    perim = _perimeter(walls) if walls is not None else None
    lossy = perim is not None

    def T(prof, stuff=None):
        if lossy:
            prof.P = perim(prof.S)
        if stuff is not None:                    # a filled segment: equivalent-fluid elements (engine.losses)
            mask = np.ones(len(prof.S), bool)
            return lambda f, q=prof: profile_T_f(np.array([f]), q, air, stuffed=mask, stuffing=stuff)[0]
        return lambda f, q=prof: profile_T(f, q, air, lossy=lossy)
    stuffing = stuffing or {}
    nodes = [f"n{i}" for i in range(len(segs))] + ["mouth"]
    for i, (a, b, fl, L) in enumerate(segs):
        net.add_twoport(nodes[i], nodes[i + 1], T(_piece(a, b if fl != "Cyl" else a, L, fl, 0.0, L, dx_cm),
                                                   stuffing.get(i + 1)))
    S5 = segs[-1][1] if segs[-1][2] != "Cyl" else segs[-1][0]
    zm = S5 * CM2
    net.add_shunt("mouth", lambda f: 1 / mouth_impedance(zm, rec["Ang"], air.k(f), air))
    drv, Mmd = composite_driver(rec["driver"], rec.get("drivers", "1"), rec.get("comment") or "Hornresp driver")
    E = rec["Eg"]
    if rec.get("Rg"):
        drv.Re += rec["Rg"]
    if cfg == "Nd":
        # Hornresp's horn with the driver at the throat S1: front-loaded (Vrc, Lrc > 0: a closed rear chamber,
        # a cylinder closed at its far end) or back-loaded (Vrc or Lrc = 0: the other face radiates directly into
        # Ang x pi as a piston of area Sd). Vtc / Atc: a throat chamber between the diaphragm and S1.
        ch = dict(rec["chamber"])
        cyl = lambda L, A: (lambda f: cylinder_T(f, L * CM, A * CM2, perim(A * CM2) if lossy else None, air))
        throat = nodes[0]
        if ch.get("Vtc", 0) > 0 and ch.get("Atc", 0) > 0:
            net.add_twoport("tc", throat, cyl(ch["Vtc"] / ch["Atc"], ch["Atc"]))
            throat = "tc"
        if ch.get("Vrc", 0) > 0 and ch.get("Lrc", 0) > 0:
            net.add_twoport("rc", "rc_closed", cyl(ch["Lrc"], ch["Vrc"] * 1e3 / ch["Lrc"]))
            other = "rc"
        else:
            sd = drv.Sd
            net.add_shunt("direct", lambda f: 1 / mouth_impedance(sd, rec["Ang"], air.k(f), air))
            other = "direct"
        net.add_driver(drv, throat, other, E, Mm=Mmd)
        return RecordModel(rec, net, zm, air)
    if cfg in ("TH", "TH1"):
        if len(segs) not in (3, 4):
            raise NotImplementedError("tapped horns need three or four segments")
        tap_a, tap_b = nodes[1], nodes[2] if (len(segs) == 3 or cfg == "TH1") else nodes[3]
        ch = dict(rec["chamber"])
        cyl = lambda L, A: (lambda f: cylinder_T(f, L * CM, A * CM2, perim(A * CM2) if lossy else None, air))
        # throat chamber Vtc / Atc (cm^3, cm^2) between the diaphragm and S2, optionally through a port Ap1 x Lp;
        # mouth chamber Vrc / Lrc (litres, cm) between the diaphragm and the mouth entry, optionally through a
        # port Ap x Lpt (no end correction for tapped horns). As Hornresp's default ("Not masked"): a chamber is a
        # cylinder of its volume and average area or length, the diaphragm at one end (matches Hornresp exactly).
        if ch.get("Vtc", 0) > 0 and ch.get("Atc", 0) > 0:
            port = ch.get("Ap1", 0) > 0 and ch.get("Lp", 0) > 0
            net.add_twoport("tc", "tc_out" if port else tap_a, cyl(ch["Vtc"] / ch["Atc"], ch["Atc"]))
            if port:
                net.add_twoport("tc_out", tap_a, cyl(ch["Lp"], ch["Ap1"]))
            tap_a = "tc"
        if ch.get("Vrc", 0) > 0 and ch.get("Lrc", 0) > 0:
            port = ch.get("Ap", 0) > 0 and ch.get("Lpt", 0) > 0
            net.add_twoport("rc", "rc_out" if port else tap_b, cyl(ch["Lrc"], ch["Vrc"] * 1e3 / ch["Lrc"]))
            if port:
                net.add_twoport("rc_out", tap_b, cyl(ch["Lpt"], ch["Ap"]))
            tap_b = "rc"
        net.add_driver(drv, tap_a, tap_b, E, Mm=Mmd)
        return RecordModel(rec, net, zm, air)
    if cfg not in ("PH1", "PH2", "PH3", "PH4"):
        raise NotImplementedError(f"Hornresp configuration {cfg} is not supported")
    if len(segs) != 4:
        raise ValueError("a compound horn needs four main segments")
    p = compound_fields(rec)
    S6, S8, S9 = p["S6"], p["S8"], p["S9"]
    L67, L78, L89, fl = p["L67"], p["L78"], p["L89"], p["f78"]
    if fl == "Cyl" or p["f67"] == "Cyl":
        h5 = _piece(S6, S6, L67, "Cyl", 0, L67, dx_cm)
        h6 = _piece(S8, S8, L78, "Cyl", 0, L78, dx_cm)
    else:
        h5 = _piece(S6, S8, L67 + L78, fl, 0, L67, dx_cm)
        h6 = _piece(S6, S8, L67 + L78, fl, L67, L67 + L78, dx_cm)
    h7 = _piece(S9 if p["f89"] == "Cyl" else S8, S9, L89, p["f89"], 0, L89, dx_cm)
    a_side, b_side, h6_end, h7_from, h7_to = (dict(n0=nodes[0], n1=nodes[1], n3=nodes[3]).get(x, x)
                                              for x in PH_TOPOLOGY[cfg])
    if h5 is not None:
        net.add_twoport("h5_closed", "j56", T(h5))
    if h6 is not None:
        net.add_twoport("j56", h6_end, T(h6))
    if h7 is not None:
        net.add_twoport(h7_from, h7_to, T(h7))
    net.add_driver(drv, a_side, b_side, E, Mm=Mmd)
    return RecordModel(rec, net, zm, air)
