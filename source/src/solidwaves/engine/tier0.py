"""Tier 0: closed-form results that need no mesh (Thiele/Small and simple indicators).

References
  R. H. Small, "Closed-box loudspeaker systems, Part I", JAES 20(10), 1972.
  R. H. Small, "Vented-box loudspeaker systems, Part I", JAES 21(5), 1973.
  A. N. Thiele, "Loudspeakers in vented boxes", Proc. IREE Aust. 22, 1961.
"""
from __future__ import annotations

import json

import numpy as np

from .driver import Driver
from .medium import AIR, Air


# ---- sealed box --------------------------------------------------------------
def sealed_box(drv: Driver, Vb: float, air: Air = AIR) -> dict:
    """Small (1972): compliance ratio, system resonance and total Q of a closed box (no box losses)."""
    alpha = drv.Vas(air) / Vb
    fc = drv.Fs * np.sqrt(1 + alpha)
    Qtc = drv.Qts * np.sqrt(1 + alpha)
    return dict(alpha=alpha, fc=fc, Qtc=Qtc)


def sealed_response(f, fc: float, Qtc: float):
    """Normalised 2nd-order high-pass response G(s) of a closed box."""
    s = 1j * np.asarray(f) / fc
    return s ** 2 / (s ** 2 + s / Qtc + 1)


# ---- vented box ----------------------------------------------------------------
def vented_response(f, drv: Driver, Vb: float, fb: float, QL: float = np.inf, air: Air = AIR):
    """Normalised 4th-order high-pass response of a vented box (Thiele 1961, Small 1973 eq. 13).

    QL is the box leakage Q; QL = inf is the lossless box.
    """
    alpha = drv.Vas(air) / Vb
    h = fb / drv.Fs
    Qt = drv.Qts
    if np.isinf(QL):
        a1 = 1 / (np.sqrt(h) * Qt)
        a2 = (alpha + 1 + h ** 2) / h
        a3 = np.sqrt(h) / Qt
    else:
        a1 = (QL + h * Qt) / (np.sqrt(h) * QL * Qt)
        a2 = (h + (alpha + 1 + h ** 2) * QL * Qt) / (h * QL * Qt)
        a3 = (h * QL + Qt) / (np.sqrt(h) * QL * Qt)
    s = 1j * np.asarray(f) / np.sqrt(drv.Fs * fb)      # s T0
    return s ** 4 / (s ** 4 + a1 * s ** 3 + a2 * s ** 2 + a3 * s + 1)


def port_tuning(Vb: float, Sp: float, L_eff: float, air: Air = AIR) -> float:
    """Helmholtz tuning fb = c/(2 pi) sqrt(Sp / (Vb L_eff)) for an acoustic length L_eff incl. end corrections."""
    return air.c / (2 * np.pi) * np.sqrt(Sp / (Vb * L_eff))


def coupled_tuning(V1: float, V2: float, Sp: float, L_eff: float, air: Air = AIR) -> float:
    """Resonance of two chambers joined by a port: fb = c/(2 pi) sqrt(Sp / L_eff (1/V1 + 1/V2))."""
    return air.c / (2 * np.pi) * np.sqrt(Sp / L_eff * (1 / V1 + 1 / V2))


def port_mass(info: dict, line: dict, outer: bool = True) -> dict:
    """Acoustic mass of a port from its Tier 1 extraction, per unit air density [1/m]: the profile's own 1/Q,
    the entry correction(s) where it opens into chambers, and - when its outer end radiates - the radiation mass
    of a flanged piston of the outer end's area (0.8217 a / S, the reactance Tier 1's radiators use at low ka).
    Also returns the narrowest area S_min and the equivalent length L_eq = S_min * M / rho, so a flared port reads
    as its bore with the length that gives the same tuning."""
    Sa, Sb = info["area_a"], info["area_b"]
    m = info["L_eff"] / Sa + line.get("entry", 0.0) / Sa + info.get("exit", 0.0) / Sb
    if outer:
        m += 0.8217 * np.sqrt(Sb / np.pi) / Sb
    S_min = float(line.get("S_min") or min(Sa, Sb))
    return dict(m=m, S_min=S_min, L_eq=S_min * m)


def port_tuning_mass(Vb: float, m: float, air: Air = AIR) -> float:
    """Helmholtz tuning from a port's acoustic mass per unit density m [1/m]: fb = c / (2 pi sqrt(V m))."""
    return air.c / (2 * np.pi * np.sqrt(Vb * m))


def port_end_correction(radius: float, inner: str = "flanged", outer: str = "flanged") -> float:
    """Classical end corrections: 0.8217 a (flanged, Norris & Sheng 1989) and 0.6133 a (unflanged, Levine & Schwinger 1948)."""
    k = dict(flanged=0.8217, unflanged=0.6133)
    return (k[inner] + k[outer]) * radius


# ---- lumped direct-radiator response (infinite baffle or sealed box) -------------------
def lumped_direct_radiator(drv: Driver, f, E: float, Vb: float | None = None, solid_angle: float = 4 * np.pi,
                           r: float = 1.0, air: Air = AIR) -> dict:
    """Lumped driver in an infinite baffle (Vb=None) or closed box; monopole radiation into solid_angle.

    Uses Mms (air load included) and no radiation resistance, i.e. the classical Thiele/Small model.
    """
    f = np.asarray(f, float)
    w = 2 * np.pi * f
    Cmb = drv.Cms if Vb is None else 1 / (1 / drv.Cms + drv.Sd ** 2 * air.rho * air.c ** 2 / Vb)
    Zm = drv.Rms + 1j * w * drv.Mms + 1 / (1j * w * Cmb)
    Ze = drv.Ze(f)
    u = E * drv.Bl / (Ze * Zm + drv.Bl ** 2)
    p = 1j * w * air.rho * drv.Sd * u / (solid_angle * r)
    return dict(u=u, p=p, Zin=Ze + drv.Bl ** 2 / Zm)


# ---- quick indicators ------------------------------------------------------------
def quarter_wave(L: float, air: Air = AIR) -> float:
    """Fundamental of a line closed at one end, c / 4L."""
    return air.c / (4 * L)


def chamber_throat_lowpass(St: float, Vc: float, air: Air = AIR) -> float:
    """Corner of the chamber compliance against the throat's characteristic impedance, c St / (2 pi V)."""
    return air.c * St / (2 * np.pi * Vc)


def cross_mode(width: float, air: Air = AIR) -> float:
    """First cross mode of a duct of the given largest width, c / 2w (1D validity limit)."""
    return air.c / (2 * width)


def _chain_name(lines: list[str]) -> str:
    """'Air 2', 'Air 3' -> 'Air 2+3'; names without a shared prefix joined by '+'."""
    heads = [n.rsplit(" ", 1) for n in lines]
    if all(len(h) == 2 and h[0] == heads[0][0] for h in heads):
        return f"{heads[0][0]} " + "+".join(h[1] for h in heads)
    return "+".join(lines)


def whole_lines(model, air: Air = AIR, f=None, skipped: list | None = None) -> list[dict]:
    """Lines cut into pieces by interfaces, read as one line (VM 09.11 FINAL: per-piece c/4L marks at about 210 / 400
    Hz where the whole closed line resonates at 175 / 326 Hz). A chain is two or more Tier 1 lines joined end to end
    at nodes that hold nothing else; each chain end is closed (nothing attached), open (a radiator or a chamber) or
    the chain is skipped (a junction of three lines). The driver on the chain (tapped, or at an end) drives it; the
    lossless 1D driving-point impedance Za of the concatenated area profile gives the first two resonances: by
    Foster's theorem Im Za rises between poles, so a - to + sign change is a zero (pressure release) and + to - a
    pole. A driver on the node between two pieces drives the chain there. Returns [dict(lines, name, length, driver,
    f=[f1, f2], kind=['zero' | 'pole', ...])]; a chain left out for a reason that hides wrong per-piece marks is added to
    skipped as (name, reason)."""
    from collections import defaultdict

    from .duct import AreaProfile, profile_T_f, shunt_volumes
    ends = defaultdict(list)
    for ln, d in model.lines.items():
        ends[d["node_a"]].append((ln, "a"))
        ends[d["node_b"]].append((ln, "b"))
    chambers = {r.info.get("node") for r in model.regions.values() if r.kind == "chamber"}
    rads = {r["node"] for r in model.radiators.values()}
    at_node = {}
    for name, dd in model.drivers.items():
        for side in ("front_node", "rear_node"):
            if dd.get(side):
                at_node.setdefault(dd[side], name)

    def joint(node):                                 # a driver on it: the chain is driven there (a tapped point)
        return len(ends[node]) == 2 and node not in chambers and node not in rads

    def other(ln, end):
        return model.lines[ln]["node_b" if end == "a" else "node_a"]

    seen, out = set(), []
    for ln0 in model.lines:
        if ln0 in seen:
            continue
        start = model.lines[ln0]["node_a"]           # walk back to a chain end
        ln, guard = ln0, 0
        while joint(start) and guard < 64:
            nxt = next(((x, e) for x, e in ends[start] if x != ln), None)
            if nxt is None or nxt[0] == ln0:
                break
            ln, start = nxt[0], other(*nxt)
            guard += 1
        chain, node, cur, nodes = [], start, ln, [start]   # then forward from it
        while cur is not None and cur not in [c for c, _ in chain]:
            fwd = model.lines[cur]["node_a"] == node
            chain.append((cur, fwd))
            node = model.lines[cur]["node_b" if fwd else "node_a"]
            nodes.append(node)
            cur = next((x for x, _ in ends[node] if x != cur), None) if joint(node) else None
        seen.update(c for c, _ in chain)
        if len(chain) < 2:
            continue

        def end_type(n):
            if n in rads or n in chambers:
                return "open"
            return "closed" if len(ends[n]) == 1 else None
        types = (end_type(start), end_type(node))
        names = [c for c, _ in chain]
        if None in types:
            continue                                     # a junction of three lines: not one line
        side = sorted({t for c, _ in chain for t in (model.lines[c].get("taps") or {}) if t not in model.drivers})
        if side:                                         # a side opening, or a diaphragm inside the line (both sides)
            if skipped is not None:
                skipped.append((_chain_name(names), "tapped by " + ", ".join(side)))
            continue
        dx, S, V, drv, k_drv = [], [], [], None, None
        if start in at_node:
            drv, k_drv = at_node[start], 0
        for i, (ln, fwd) in enumerate(chain):
            if drv is None and i and nodes[i] in at_node:   # a driver on the node between two pieces
                drv, k_drv = at_node[nodes[i]], len(dx)
            d = model.lines[ln]
            p = d["profile"]
            n0 = len(dx)
            n = len(p.S)
            ev = shunt_volumes(p)
            order = slice(None) if fwd else slice(None, None, -1)
            dx += list(np.asarray(p.dx)[order])
            S += list(np.asarray(p.S)[order])
            V += list(np.asarray(ev, float)[order])
            for name, k in sorted((d.get("taps") or {}).items(), key=lambda t: t[1]):
                if drv is None and name in model.drivers:
                    drv, k_drv = name, n0 + (int(k) if fwd else n - int(k))
        if drv is None and node in at_node:
            drv, k_drv = at_node[node], len(dx)
        if drv is None:
            if skipped is not None:
                skipped.append((_chain_name(names), "no driver on it"))
            continue
        ff = np.geomspace(10.0, 4000.0, 1500) if f is None else np.asarray(f, float)
        Y = np.zeros(len(ff), complex)
        ok = True
        for back, part, kind in ((True, slice(0, k_drv), types[0]), (False, slice(k_drv, len(dx)), types[1])):
            idx = np.arange(len(dx))[part]
            if back:                                     # from the driver back to the chain's start (not the part
                idx = idx[::-1]                          # after it, which also starts at 0 for a driver at the start)
            if not len(idx):
                if kind == "open":
                    ok = False                           # the driver right at an opening: no line to resonate
                continue
            T = profile_T_f(ff, AreaProfile(np.asarray(dx)[idx], np.asarray(S)[idx], None, np.asarray(V)[idx]), air)
            Y += T[:, 1, 0] / T[:, 0, 0] if kind == "closed" else T[:, 1, 1] / T[:, 0, 1]
        if not ok:
            if skipped is not None:
                skipped.append((_chain_name(names), "driver at its opening"))
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            X = np.imag(1.0 / Y)
        fs, kinds = [], []
        for i in range(len(ff) - 1):
            a, b = X[i], X[i + 1]
            if not (np.isfinite(a) and np.isfinite(b)) or np.sign(a) == np.sign(b) or a == 0:
                continue
            zero = a < 0 < b
            if zero:                                     # X through 0: interpolate X
                t = -a / (b - a)
            else:                                        # X through infinity: interpolate 1/X
                t = (1 / a) / (1 / a - 1 / b)
            fs.append(float(np.exp(np.log(ff[i]) + t * (np.log(ff[i + 1]) - np.log(ff[i])))))
            kinds.append("zero" if zero else "pole")
            if len(fs) == 2:
                break
        if fs:
            out.append(dict(lines=names, name=_chain_name(names), length=float(np.sum(dx)), driver=drv, f=fs,
                            kind=kinds, ends=types))
    return out


def whole_line_marks(model, markers: list, air: Air = AIR, skipped: list | None = None,
                     chains_out: list | None = None) -> tuple[list, dict]:
    """The plots' Tier 0 marks with each chain of line pieces (whole_lines) as one line: the pieces' own 'λ/4' marks
    dropped, the chain's first two resonances added as '<name> λ/4' and '<name> λ/2'. Returns (markers, tips); chains
    left with their pieces' marks go to skipped as (name, reason); the chains themselves to chains_out (the Line
    tab's λ/4 of a piece: the whole line's)."""
    chains = whole_lines(model, air, skipped=skipped)
    if chains_out is not None:
        chains_out.extend(chains)
    pieces = {ln for c in chains for ln in c["lines"]}
    out = [(t, fm) for t, fm in markers if not (t.endswith(" λ/4") and t[:-4] in pieces)]
    tips = {}
    for c in chains:
        what = " + ".join(c["lines"])
        for k, (fm, kind) in enumerate(zip(c["f"], c["kind"])):
            lab = f"{c['name']} {('λ/4', 'λ/2')[k]}"
            out.append((lab, fm))
            tips[lab] = (f"Whole line {what}, {c['length'] * 1e3:.0f} mm: Za {kind} at {c['driver']}, 1D lossless")
    return out, tips


# ---- lumped box model (the textbook curve the Tier 1 plots are compared with) -----------------
def lumped_box(drv: Driver, f, E: float, Vb: float | None = None, fb: float | None = None, QL: float = np.inf,
               solid_angle: float = 4 * np.pi, r: float = 1.0, air: Air = AIR) -> dict:
    """Classical lumped model of a driver in free air (Vb None), a closed box (fb None) or a vented box tuned to
    fb: box compliance Vb/(rho c^2), port mass from fb, leakage resistance from QL; cone and port radiate as
    monopoles at one point into solid_angle at distance r. Returns u (cone velocity), x, p, Zin, U_port."""
    f = np.asarray(f, float)
    w = 2 * np.pi * f
    Zm = drv.Rms + 1j * w * drv.Mms + 1 / (1j * w * drv.Cms)
    Y = np.zeros_like(w, complex)                      # box admittance seen by the cone's rear
    Map = None
    if Vb is not None:
        Cab = Vb / (air.rho * air.c ** 2)
        Y = Y + 1j * w * Cab
        if fb:
            Map = 1 / ((2 * np.pi * fb) ** 2 * Cab)
            Y = Y + 1 / (1j * w * Map)
        if np.isfinite(QL):
            Y = Y + (2 * np.pi * (fb or drv.Fs)) * Cab / QL
    Zbox = np.where(np.abs(Y) > 0, drv.Sd ** 2 / np.where(np.abs(Y) > 0, Y, 1), 0)
    Ze = drv.Ze(f)
    u = E * drv.Bl / (Ze * (Zm + Zbox) + drv.Bl ** 2)
    pb = np.where(np.abs(Y) > 0, -drv.Sd * u / np.where(np.abs(Y) > 0, Y, 1), 0)
    Up = pb / (1j * w * Map) if Map else np.zeros_like(u)
    p = 1j * w * air.rho * (drv.Sd * u + Up) / (solid_angle * r)
    return dict(u=u, x=u / (1j * w), p=p, Zin=Ze + drv.Bl ** 2 / (Zm + Zbox), U_port=Up)


def keele_vented(drv: Driver, air: Air = AIR) -> dict:
    """Textbook vented alignment for a driver (Keele's fit to the flat Thiele/Small alignments, QL ~ 7):
    Vb = 15 Qts^2.87 Vas, fb = 0.42 Fs Qts^-0.9, F3 = 0.26 Fs Qts^-1.4."""
    q = drv.Qts
    return dict(Vb=15 * q ** 2.87 * drv.Vas(air), fb=0.42 * drv.Fs * q ** -0.9, F3=0.26 * drv.Fs * q ** -1.4)


def f3(f, H) -> float | None:
    """Lowest frequency where |H| rises through -3 dB of its value at the top of the band."""
    a = np.abs(np.asarray(H))
    ref = a[-1]
    idx = np.nonzero(a >= ref / np.sqrt(2))[0]
    return float(f[idx[0]]) if len(idx) and idx[0] > 0 else None


def refused_drivers(definition) -> dict[str, str]:
    """{driver element: why it is not simulated} for entries the driver check refuses (driver_check.refusal, as the
    setup check for Tier 1): Tier 0 lists the reason and draws and computes nothing from them."""
    from .driver_check import refusal
    out = {}
    for d in definition.of_kind("driver"):
        why = refusal(d.params.get("driver"))
        if why:
            out[d.name] = why
    return out


def _region_nodes(r) -> set:
    """The network nodes of a region as the textbook (Tier 0) sees it: a chamber's one node, or every terminal node of
    a Tier 2 (FEM) space of a whole-interior run, which Tier 0 treats as one lumped chamber."""
    if r.kind == "chamber":
        return {r.info.get("node")}
    if r.kind == "tier2":
        return set((r.info.get("nodes") or {}).values())
    return set()


def _chamber_at(model, node):
    """The chamber (or Tier 2 space, lumped) holding this network node, or None."""
    return next((x for x in model.regions.values() if x.kind in ("chamber", "tier2") and node in _region_nodes(x)),
                None)


def _textbook_port(model, ln: str, d: dict) -> tuple[dict, dict]:
    """(line, info) of a port line for the textbook formulas (port_mass): its outer end (a radiator) as b, as Tier 1
    orients a port next to a chamber; an end that opens into a Tier 2 chamber takes its extracted entry correction
    (B-085: assembled for the lumped fallback); where none was extracted, the classical flanged end 0.8217 a (Norris &
    Sheng 1989) stands in for it."""
    info = model.regions[ln].info
    line, inf = dict(d), dict(info)
    if d["a"] in model.radiators and d["b"] not in model.radiators:
        line.update(a=d["b"], b=d["a"], node_a=d["node_b"], node_b=d["node_a"], entry=info.get("exit", 0.0))
        inf.update(area_a=info["area_b"], area_b=info["area_a"], exit=d.get("entry", 0.0))
    ra, rb = _chamber_at(model, line["node_a"]), _chamber_at(model, line["node_b"])
    if ra is not None and ra.kind == "tier2" and not line.get("entry"):
        line["entry"] = 0.8217 * float(np.sqrt(inf["area_a"] / np.pi))
    if rb is not None and rb.kind == "tier2" and not inf.get("exit"):
        inf["exit"] = 0.8217 * float(np.sqrt(inf["area_b"] / np.pi))
    return line, inf


def _rear_box(build, definition, model, name, regions, air: Air = AIR):
    """The driver's rear chamber and how it is loaded: ("closed", region) | ("vented", region, fb, port) | None."""
    bd = build.drivers.get(name)
    if not bd:
        return None
    rear = regions.get(bd["rear"])
    if rear is None or rear["exterior"] or bd.get("front") != "Exterior":
        return None
    from .definition import terminal_caps
    caps = terminal_caps(build, rear)                    # (a driver with a sealed rear in the box: a wall of it)
    if caps == [name]:
        return ("closed", rear)
    if model is None:
        return None
    roles = definition.surface_roles()
    other = [c for c in caps if c != name]
    nodes = _region_nodes(model.regions[rear["name"]]) if rear["name"] in model.regions else set()
    for ln, d0 in model.lines.items():
        if not all(roles.get(x) == "port end" for x in (d0["a"], d0["b"])):
            continue
        d, inf = _textbook_port(model, ln, d0)
        if d["node_a"] in nodes and d["b"] in model.radiators and set(other) <= {d["a"], d["b"]}:
            pm = port_mass(inf, d)
            return ("vented", rear, port_tuning_mass(rear["volume"], pm["m"], air), definition.owner(d["a"]))
    return None


def tier0_curves(build, definition, model, f, air: Air = AIR) -> dict:
    """Textbook (Tier 0) curves to draw dotted on the Tier 1 plots: per driver whose front faces the outside and
    whose rear sees a closed box, or a box with one port to the outside, or is sealed in the driver (the driver
    alone, no box). Lossless box, free field; the pressure
    is for 1 m and `position` is where the driver is, so `tier0_spl` can move it to any listening point."""
    from .driver import driver_from_entry
    from .measured import with_zma
    regions = {r["name"]: r for r in build.regions}
    out = {}
    refused = refused_drivers(definition)
    for d in definition.of_kind("driver"):
        if d.name in refused:                            # incomplete entry: no curve (the table says why)
            continue
        bd = build.drivers.get(d.name) or {}
        box = ("sealed",) if bd.get("sealed_rear") and bd.get("front") == "Exterior" else \
            _rear_box(build, definition, model, d.name, regions, air)
        if box is None:
            continue
        drv = driver_from_entry(with_zma(d.params["driver"], d.params))   # the coil as Tier 1 has it
        E = d.params.get("E", 2.83)
        if box[0] == "sealed":                           # its own rear chamber is in the T/S parameters
            res = lumped_box(drv, f, E, air=air)
            label = "Tier 0: Sealed back"
        elif box[0] == "closed":
            res = lumped_box(drv, f, E, box[1]["volume"], air=air)
            label = f"Tier 0: closed box {box[1]['volume'] * 1e3:.1f} L"
        else:
            res = lumped_box(drv, f, E, box[1]["volume"], box[2], air=air)
            label = f"Tier 0: vented box {box[1]['volume'] * 1e3:.1f} L, fb {box[2]:.1f} Hz"
        pos = build.surfaces.get(d.name, {}).get("centre")
        out[d.name] = dict(res, label=label, position=None if pos is None else np.asarray(pos, float))
    return out


def tier0_spl(curves: dict, point, f, air: Air = AIR) -> dict | None:
    """The Tier 0 pressure at a listening point: every driver's textbook curve moved from 1 m to its distance from
    the point (amplitude 1/d, delay d/c) and summed, so it compares with the Tier 1 total there."""
    point = np.asarray(point, float)
    k = 2 * np.pi * np.asarray(f) / air.c
    p, n = 0, 0
    for c in curves.values():
        if c.get("position") is None:
            continue
        dist = max(float(np.linalg.norm(point - c["position"])), 1e-3)
        p = p + c["p"] * np.exp(-1j * k * (dist - 1.0)) / dist
        n += 1
    if not n:
        return None
    kinds = sorted({c["label"].split(":")[1].split(" (")[0].strip() for c in curves.values()})
    what = kinds[0] if len(kinds) == 1 else "textbook boxes"
    label = f"Tier 0: {what}" if n == 1 else f"Tier 0: {n} drivers, {what}"
    return dict(p=p, label=label + ", free field")


def lumped_network_spl(definition, model, f, r: float = 1.0, air: Air = AIR):
    """The Tier 1 network with every port replaced by its lumped mass (port_mass: path, inner and outer end
    corrections) and lossless chambers: the textbook (Tier 0) version of a box with ports, e.g. a bandpass.
    Returns the pressure at r on the axis of the first driver facing out (or the first radiator), or None
    when a line other than a port is part of the network (a horn or a TL has no lumped equivalent)."""
    from .definition import PORT_ENDS, port_end
    from .driver import driver_from_entry
    from .measured import with_zma
    from .network import Network
    from .radiation import Radiator
    ends = {port_end(e.name, k) for e in definition.of_kind("port") for k in PORT_ENDS}
    if any(not ({d["a"], d["b"]} <= ends) for d in model.lines.values()):
        return None
    if refused_drivers(definition):                      # a driver of the network has incomplete data
        return None
    net = Network(air)
    for x in model.regions.values():
        if x.kind == "chamber":
            net.add_compliance(x.info["node"], x.volume)
        elif x.kind == "tier2":                          # a Tier 2 space (whole-interior run): one lumped chamber,
            nodes = sorted(_region_nodes(x))             # its terminal nodes joined to it by a short link (as the
            if any(n.endswith((":front", ":rear")) for n in (x.info.get("nodes") or {})):   # Tier 1 fallback); a
                return None                              # driver with both sides in it would be shorted: no lumped model
            centre = f"{x.name}@tier0"
            net.add_compliance(centre, x.volume)
            from .tier2 import LINK_MASS
            M = air.rho * LINK_MASS
            for n in nodes:
                net.add_series(n, centre, lambda fi, M=M: 1j * 2 * np.pi * fi * M)
    for ln, d0 in model.lines.items():
        d, inf = _textbook_port(model, ln, d0)
        out = d["b"] in model.radiators
        M = air.rho * port_mass(inf, d, outer=out)["m"]
        net.add_series(d["node_a"], d["node_b"], lambda fi, M=M: 1j * 2 * np.pi * fi * M)
    pos = None
    for dd in definition.of_kind("driver"):
        x = model.drivers.get(dd.name)
        if x is None:
            continue
        drv = driver_from_entry(with_zma(dd.params["driver"], dd.params))   # the coil as Tier 1 has it
        for side in ("front", "rear"):
            if x[side] is None and not (side == "rear" and x.get("sealed_rear")):
                rad = model.radiators[f"{dd.name}:{side}"]
                net.add_radiator(rad["node"], Radiator(f"{dd.name}:{side}", np.asarray(rad["position"]), drv.Sd))
                pos = pos if pos is not None else np.asarray(rad["position"])
        net.add_driver(drv, x["front_node"], x["rear_node"], dd.params.get("E", 2.83), name=dd.name)
    for name, rad in model.radiators.items():
        if rad["kind"] == "boundary":
            net.add_radiator(rad["node"], Radiator(name, np.asarray(rad["position"]), rad["area"]))
            pos = pos if pos is not None else np.asarray(rad["position"])
    if pos is None:
        return None
    ear = pos + np.array([0.0, 0.0, r]) if pos is not None else None
    p = np.array([sum(net.pressure(net.solve(float(fi)), ear).values()) for fi in f])
    return p


def passband(f, p, drop: float = 3.0) -> tuple[float, float, float] | None:
    """Lower and upper -drop dB frequencies around the maximum of |p|, and the maximum level (dB SPL)."""
    L = 20 * np.log10(np.abs(p) / 2e-5)
    i = int(np.argmax(L))
    ok = L >= L[i] - drop
    lo, hi = i, i
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < len(L) - 1 and ok[hi + 1]:
        hi += 1
    if lo == 0 or hi == len(L) - 1:
        return None
    return float(f[lo]), float(f[hi]), float(L[i])


# ---- indicators for a defined enclosure ---------------------------------------------------
GROUPS = ("Driver", "Box alignment", "Passive radiator", "Air spaces", "Ports and lines", "Radiation and listening")


def indicators(build, definition, model=None, air: Air = AIR) -> list[dict]:
    """Closed-form indicators for a definition: rows of {group, item, value, unit, note}, text only.

    From the build alone: driver figures (EBP, efficiency, sensitivity, Vd, inductance corner), closed-box
    alignment, air volumes and the first standing waves of chambers, radiation figures (baffle step, beaming,
    interference between sources, floor notch). With a Tier 1 model (lengths along the lines known): the chamber
    / throat low-pass, line and port pipe resonances, the 1D validity limit of lines, port tunings and the
    vented-box alignment. Every note says which formula and assumption the value comes from.
    """
    from .definition import caps_text, names_text
    from .driver import driver_from_entry
    from .driver_check import entry_problems, summary
    rows = []

    def row(group, item, value, unit, note=""):
        rows.append(dict(group=group, item=item, value=float(value), unit=unit, note=note))

    regions = {r["name"]: r for r in build.regions}
    kinds = {n: r.kind for n, r in model.regions.items()} if model is not None else {}
    c = air.c
    # -- drivers: identical ones (same parameters) in one block; refused entries first, with the check's reason
    refused = refused_drivers(definition)
    for d in definition.of_kind("driver"):
        if d.name in refused:
            e = d.params.get("driver")
            nm = e.get("name", "") if isinstance(e, dict) else ""
            short = summary(entry_problems(e)) if isinstance(e, dict) and e else "no driver data"   # what is missing
            rows.append(dict(group="Driver", item=f"{d.name}: {nm}" if nm else d.name, value=float("nan"), unit="",
                             note=refused[d.name], level="error", text=short))
    ok = [d for d in definition.of_kind("driver") if d.name not in refused]
    groups = {}
    for d in ok:
        groups.setdefault(json.dumps(d.params["driver"], sort_keys=True), []).append(d)
    for ds in groups.values():
        d = ds[0]
        drv = driver_from_entry(d.params["driver"])
        n = len(ds)
        who = d.name if n == 1 else names_text([x.name for x in ds])
        row("Driver", f"{d.name}: {drv.name}" if n == 1 else f"{who}: {n} x {drv.name}", drv.Qts, "Qts",
            f"Fs {drv.Fs:.1f} Hz, Vas {drv.Vas(air) * 1e3:.1f} L, Qes {drv.Qes:.3f}, Qms {drv.Qms:.2f}"
            + ("" if n == 1 else ". Figures per driver."))
        ebp = drv.Fs / drv.Qes
        reading = "a sealed box" if ebp < 50 else ("a vented box" if ebp > 100 else "a sealed or a vented box")
        row("Driver", f"{who}: EBP (Fs/Qes)", ebp, "Hz", f"Suits {reading}. Below 50 Hz sealed, above 100 Hz "
            "vented.")
        eta = 4 * np.pi ** 2 / c ** 3 * drv.Fs ** 3 * drv.Vas(air) / drv.Qes
        sens = 10 * np.log10(eta * air.rho * c / (2 * np.pi * 2e-5 ** 2)) + 10 * np.log10(2.83 ** 2 / drv.Re)
        row("Driver", f"{who}: sensitivity", sens, "dB", f"η0 = 4π²·Fs³·Vas / (c³·Qes) = {eta * 100:.2f} %. 2.83 V "
            "at 1 m on an infinite baffle, as on datasheets." + ("" if n == 1 else " One driver."))
        if drv.Xmax:
            row("Driver", f"{who}: Vd = Sd·Xmax", drv.Sd * drv.Xmax * 1e6, "cm³",
                f"Sd {drv.Sd * 1e4:.0f} cm² x Xmax {drv.Xmax * 1e3:.1f} mm. The air the cone can move."
                + ("" if n == 1 else f" {n} drivers: {n * drv.Sd * drv.Xmax * 1e6:.0f} cm³."))
        if drv.Le > 0:
            row("Driver", f"{who}: inductance corner", drv.Re / (2 * np.pi * drv.Le), "Hz",
                "Re / 2πLe. Above it, the voice-coil inductance rolls the response off.")
        sealed = [x.name for x in ds if (build.drivers.get(x.name) or {}).get("sealed_rear")]
        if sealed:
            row("Box alignment", f"{names_text(sealed)} · Rear: Sealed back", drv.Fs, "Hz",
                f"Fs and Qts {drv.Qts:.2f} of the driver in its own rear chamber. The cabinet air does not load it.")
        # -- alignment: drivers of the group loading the same box share it (N drivers = one with N x Vas)
        boxes = {}
        for x in ds:
            box = _rear_box(build, definition, model, x.name, regions, air)
            if box:
                sig = (box[0], box[1]["name"]) + ((round(box[2], 3), box[3]) if box[0] == "vented" else ())
                boxes.setdefault(sig, (box, []))[1].append(x.name)
        for box, names in boxes.values():
            k = len(names)
            nm = names_text(names)
            share = "" if k == 1 else f", shared by {k} drivers as N x Vas"
            if box[0] == "closed":
                V = box[1]["volume"]
                sb = sealed_box(drv, V / k, air)
                ff = np.geomspace(5, 2000, 2000)
                row("Box alignment", f"{nm}: closed box {box[1]['name']}", sb["fc"], "Hz",
                    f"fc. Qtc {sb['Qtc']:.3f}, alpha {sb['alpha']:.2f}, Vb {V * 1e3:.2f} L{share}. Small 1972, "
                    "lossless box.")
                F3 = f3(ff, sealed_response(ff, sb["fc"], sb["Qtc"]))
                if F3:
                    row("Box alignment", f"{nm}: closed box F3", F3, "Hz", "-3 dB point of the ideal 2nd-order response")
                if drv.Qts < 0.7:
                    Vt = drv.Vas(air) / ((0.707 / drv.Qts) ** 2 - 1)
                    row("Box alignment", f"{nm}: box for Qtc 0.707", k * Vt * 1e3, "L", "closed box volume for a "
                        f"maximally flat response with {'this driver' if k == 1 else f'these {k} drivers'}")
            else:
                V, fb = box[1]["volume"], box[2]
                ff = np.geomspace(5, 2000, 2000)
                F3 = f3(ff, vented_response(ff, drv, V / k, fb, 7.0, air))
                row("Box alignment", f"{nm}: vented box {box[1]['name']} + {box[3]}", fb, "Hz",
                    f"fb. Vb {V * 1e3:.2f} L{share}, h = fb/Fs {fb / drv.Fs:.2f}, alpha {k * drv.Vas(air) / V:.2f}"
                    + (f", F3 {F3:.1f} Hz at QL 7." if F3 else "."))
                kv = keele_vented(drv, air)
                row("Box alignment", f"{nm}: textbook vented box", k * kv["Vb"] * 1e3, "L",
                    f"Keele's fit to the flat alignments for Qts {drv.Qts:.2f}: fb {kv['fb']:.1f} Hz, F3 {kv['F3']:.1f} Hz")
    # -- passive radiators: alone (fp with its tuning mass) and with the box they load (closed-form fb)
    from .passive import fb_closed_form, pr_from_entry
    prs = {}
    for d in definition.of_kind("passive_radiator"):
        if d.params.get("pr") and d.name in build.drivers:
            bd = build.drivers[d.name]
            box = next((x for x in (bd["rear"], bd["front"]) if x and not regions.get(x, {}).get("exterior", True)), None)
            prs.setdefault((json.dumps(d.params["pr"], sort_keys=True), float(d.params.get("added_mass") or 0.0), box),
                           []).append(d)
    for (_, added, box), ds in prs.items():
        pr = pr_from_entry(ds[0].params["pr"])
        n = len(ds)
        who = ds[0].name if n == 1 else names_text([x.name for x in ds])
        row("Passive radiator", f"{who}: {pr.name}, fp", pr.fp(added), "Hz",
            f"1 / 2π·√(Mmp·Cmp). Mmp {pr.mass(added) * 1e3:.0f} g with {added * 1e3:.0f} g added, Cmp "
            f"{pr.Cmp * 1e3:.3f} mm/N. The notch in the response.")
        if box is not None:
            V = regions[box]["volume"]
            row("Passive radiator", f"{who} on {box}: fb", fb_closed_form(pr, V, n, added, air), "Hz",
                f"{n} PR{'s' if n > 1 else ''} on {V * 1e3:.1f} L. The PR mass against the PR and box compliances, "
                "lossless. Tier 1 adds the driver and the losses.")
        drv = [x for x in ok if x.params.get("driver")]
        if drv:
            Vd = driver_from_entry(drv[0].params["driver"]).Sd * (drv[0].params["driver"].get("Xmax") or 0.0)
            if Vd and pr.Xmech:
                row("Passive radiator", f"{who}: Vd against the driver's", n * pr.Sp * pr.Xmech / Vd, "x",
                    "Sp Xmech of the PRs over Sd Xmax of the first driver. Aim for 2 or more, or the PRs run out of "
                    "travel first.")
    # -- air spaces
    for r in build.regions:
        if r["exterior"] or r["volume"] < 1e-5:
            continue
        kind = {"chamber": "chamber", "line": "1D line", "tier2": "Tier 2 (FEM)"}.get(kinds.get(r["name"]), "")
        row("Air spaces", f"{r['name']}: volume", r["volume"] * 1e3, "L",
            (kind + " · " if kind else "") + "bounded by " + (caps_text(r["caps"], definition) or "walls only"))
        if kinds.get(r["name"]) != "line" and r.get("bbox") is not None:
            b = np.asarray(r["bbox"])
            dims = sorted(b[3:] - b[:3], reverse=True)
            row("Air spaces", f"{r['name']}: first standing wave", c / (2 * dims[0]), "Hz",
                f"c/2L along its longest inside dimension, {dims[0] * 1e3:.0f} mm. Then {c / (2 * dims[1]):.0f} and "
                f"{c / (2 * dims[2]):.0f} Hz. Stuffing or bracing matters here.")
    # -- ports and lines (after Tier 1)
    roles = definition.surface_roles()
    for name, s_ in build.surfaces.items():
        sides = [regions.get(s_["plus"]), regions.get(s_["minus"])]
        if None in sides or any(r["exterior"] for r in sides) or roles.get(name) == "port end":
            continue                                     # a port's end: see the port tunings instead
        for ch, ln in (sides, sides[::-1]):
            if kinds.get(ch["name"]) == "chamber" and kinds.get(ln["name"]) == "line":
                row("Ports and lines", f"{ch['name']} -> {ln['name']} through {name}",
                    chamber_throat_lowpass(s_["area"], ch["volume"], air), "Hz",
                    f"chamber / throat low-pass c·St/(2πV): St {s_['area'] * 1e4:.0f} cm², V {ch['volume'] * 1e3:.2f} L")
    if model is not None:
        for ln, d in model.lines.items():
            L = d["profile"].length
            r = model.regions[ln]
            port = all(roles.get(x) == "port end" for x in (d["a"], d["b"]))
            owner = definition.owner(d["a"]) if port else ln
            if port:
                row("Ports and lines", f"{owner}: pipe resonance", c / (2 * L), "Hz",
                    f"c/2L, open at both ends, path length {L * 1e3:.0f} mm. A peak in the port's output and a dip "
                    "in the total.")
            else:
                row("Ports and lines", f"{ln}: quarter-wave", quarter_wave(L, air), "Hz",
                    f"c/4L along the mean path, {L * 1e3:.0f} mm.")
            H = r.info.get("height")
            Smax = r.info.get("S_max") or float(d["profile"].S.max())
            ends = [build.surfaces.get(x, {}).get("width", 0.0) for x in (d["a"], d["b"])]
            w = max([max(Smax / H, H) if H else 2 * np.sqrt(Smax / np.pi)] + ends)
            row("Ports and lines", f"{owner}: 1D limit", cross_mode(w, air), "Hz",
                f"c/2w, largest width {w * 1e3:.0f} mm" + (", the extrusion depth" if H and w == H else "")
                + ". First cross-mode. Above it, the 1D model of this line is not reliable.")
            dt, inf = _textbook_port(model, ln, d) if port else (d, r.info)
            chamber = _chamber_at(model, dt["node_a"])   # (a Tier 2 space of a whole-interior run: its lumped
            chamber_b = _chamber_at(model, dt["node_b"])  # volume, as the textbook model has it)
            if chamber is not None and chamber_b is not None and port and chamber_b is not chamber:
                pm = port_mass(inf, dt, outer=False)
                fc = air.c / (2 * np.pi) * np.sqrt((1 / chamber.volume + 1 / chamber_b.volume) / pm["m"])
                row("Ports and lines", f"{chamber.name} + {owner} + {chamber_b.name}: coupled tuning", fc, "Hz",
                    f"Two chambers joined by a port, V {chamber.volume * 1e3:.2f} + {chamber_b.volume * 1e3:.2f} L. Port "
                    f"narrowest {pm['S_min'] * 1e4:.1f} cm², equivalent length {pm['L_eq'] * 1e3:.0f} mm with both "
                    "end corrections.")
            elif chamber is not None and port and dt["b"] in model.radiators:
                pm = port_mass(inf, dt)
                row("Ports and lines", f"{chamber.name} + {owner}: Helmholtz tuning",
                    port_tuning_mass(chamber.volume, pm["m"], air), "Hz",
                    f"fb. Vb {chamber.volume * 1e3:.2f} L, port narrowest {pm['S_min'] * 1e4:.1f} cm², equivalent "
                    f"length {pm['L_eq'] * 1e3:.0f} mm. That is the path {L * 1e3:.0f} mm plus the inner end and the "
                    "flanged outer end, 0.82a.")
    # -- ports before a Tier 1 run: a first tuning from the port's own air (its volume over the mean end area)
    if model is None:
        for pn, pi in (build.ports or {}).items():
            joins = pi.get("joins") or []
            if not pi.get("volume") or "area_a" not in pi or len(joins) != 2:
                continue
            box = [regions.get(j) for j in joins if j != "Exterior"]
            if len(box) != 1 or box[0] is None or box[0]["exterior"] or "Exterior" not in joins:
                continue
            S = (pi["area_a"] + pi["area_b"]) / 2
            L = pi["volume"] / S
            L_eff = L + port_end_correction(np.sqrt(S / np.pi), "flanged", "unflanged")
            row("Ports and lines", f"{box[0]['name']} + {pn}: Helmholtz tuning before Tier 1",
                port_tuning(box[0]["volume"], S, L_eff, air), "Hz",
                f"Vb {box[0]['volume'] * 1e3:.2f} L, port {S * 1e4:.1f} cm², length {L * 1e3:.0f} mm plus end "
                "corrections. The length is the port's air over its mean end area. Tier 1 gives the tuning from the "
                "path.")
    # -- bandpass (no driver side faces the outside) and horns (Keele 1975), after Tier 1
    if model is not None:
        bp = [d for d in ok if d.name in model.drivers
              and model.drivers[d.name]["front"] is not None and model.drivers[d.name]["rear"] is not None]
        if bp:
            ff = np.geomspace(5, 2000, 800)
            try:                                         # (a network the textbook model cannot solve: no row, the
                p = lumped_network_spl(definition, model, ff, air=air)   # other indicators kept)
            except (np.linalg.LinAlgError, ValueError, KeyError):
                p = None
            band = passband(ff, p) if p is not None else None
            if band is not None:
                drv = driver_from_entry(bp[0].params["driver"])
                eta = 4 * np.pi ** 2 / c ** 3 * drv.Fs ** 3 * drv.Vas(air) / drv.Qes
                sens = 10 * np.log10(eta * air.rho * c / (2 * np.pi * 2e-5 ** 2)) + 10 * np.log10(2.83 ** 2 / drv.Re)
                E = bp[0].params.get("E", 2.83)
                gain = band[2] - 20 * np.log10(E / 2.83) - sens + 20 * np.log10(2)   # free field 1 m -> half space
                row("Box alignment", "Bandpass: passband", band[0], "Hz",
                    f"To {band[1]:.0f} Hz at -3 dB. Lumped chambers and port masses, lossless, free field.")
                row("Box alignment", "Bandpass: passband gain", gain, "dB",
                    f"Peak level against the driver's half-space sensitivity, {sens:.1f} dB. Positive is louder than "
                    "the driver on an infinite baffle.")
        for ln, d in model.lines.items():
            port = all(roles.get(x) == "port end" for x in (d["a"], d["b"]))
            if port or d["b"] not in model.radiators:
                continue
            prof = d["profile"]
            S1, S2, L = float(prof.S[0]), float(prof.S[-1]), prof.length
            if S2 > 1.5 * S1 and L > 0:
                m_ = np.log(S2 / S1) / L
                row("Ports and lines", f"{ln}: flare cutoff", c * m_ / (4 * np.pi), "Hz",
                    f"c·m/(4π) of an exponential horn, {S1 * 1e4:.0f} to {S2 * 1e4:.0f} cm² over {L * 1e3:.0f} mm. "
                    "Below it, the horn stops loading the driver.")
            feeds = [dd for dd in ok if dd.name in model.drivers and
                     d["node_a"] in (model.drivers[dd.name]["front_node"], model.drivers[dd.name]["rear_node"])]
            ch_a = _chamber_at(model, d["node_a"])
            if not feeds and ch_a is not None:
                feeds = [dd for dd in ok if dd.name in model.drivers and
                         _region_nodes(ch_a) & {model.drivers[dd.name]["front_node"], model.drivers[dd.name]["rear_node"]}]
            for dd in feeds:
                drv = driver_from_entry(dd.params["driver"])
                row("Ports and lines", f"{ln}: horn low corner of {dd.name}", drv.Fs / (2 * drv.Qts), "Hz",
                    f"Keele: Fs / (2 Qts), Qts {drv.Qts:.2f}. The horn's passband starts near here if the flare and "
                    "the rear chamber allow it.")
                row("Ports and lines", f"{ln}: horn mass corner of {dd.name}", 2 * drv.Fs / drv.Qts, "Hz",
                    "Keele: 2 Fs / Qts. Above it, the moving mass rolls the horn's output off.")
    # -- radiation and listening
    sources = []                                         # (name, centre, radius) of everything radiating outside
    for d in ok:
        bd, s_ = build.drivers.get(d.name), build.surfaces.get(d.name)
        if bd and s_ is not None and bd.get("front") == "Exterior":
            drv = driver_from_entry(d.params["driver"])
            sources.append((f"{d.name} front", np.asarray(s_["centre"]), np.asarray(s_["normal"]) * (
                1 if s_.get("method") == "faces" else d.params.get("front_sign", 1)), np.sqrt(drv.Sd / np.pi)))
    for name, s_ in build.surfaces.items():
        if roles.get(name) == "driver" or not s_.get("separates", True) or "Exterior" not in (s_["plus"], s_["minus"]):
            continue
        n = np.asarray(s_["normal"]) * (1 if s_["plus"] == "Exterior" else -1)
        sources.append((definition.owner(name) if definition.owner(name) != name else name, np.asarray(s_["centre"]), n,
                        np.sqrt(s_["area"] / np.pi)))
    size = build.size if build.size is not None else None
    for nm, x, n, a in sources:
        row("Radiation and listening", f"{nm}: beaming starts", c / (2 * np.pi * a), "Hz",
            f"ka = 1 at an equivalent radius of {a * 1e3:.0f} mm. Above it, the output narrows towards the axis.")
        if size is not None and nm.endswith("front"):
            k = int(np.argmax(np.abs(n)))
            W = min(size[i] for i in range(3) if i != k)
            row("Radiation and listening", f"{nm}: baffle step", c / (np.pi * W), "Hz",
                f"c/(πW), baffle width {W * 1e3:.0f} mm. Below it, the output spreads into full space and drops "
                "6 dB. Tier 1 does not model it.")
    for i in range(len(sources)):
        for j in range(i + 1, len(sources)):
            dist = float(np.linalg.norm(sources[i][1] - sources[j][1]))
            if dist > 1e-3:
                row("Radiation and listening", f"{sources[i][0]} / {sources[j][0]}: first off-axis cancellation",
                    c / (2 * dist), "Hz", f"c/2d, {dist * 1e3:.0f} mm apart. In directions where their paths differ "
                    "by half a wavelength.")
    for ear, pt in build.ears.items():
        for fl in build.floors:
            if not sources:
                break
            x = sources[0][1]
            img = x.copy()
            img[fl["axis"]] = 2 * fl["value"] - img[fl["axis"]]
            delta = float(np.linalg.norm(img - pt) - np.linalg.norm(x - pt))
            if delta > 1e-3:
                row("Radiation and listening", f"{ear}: {fl.get('kind', 'floor')} reflection notch, {fl['name']}",
                    c / (2 * delta), "Hz",
                    f"c/(2Δ), the reflected path {delta * 1e3:.0f} mm longer than the direct one from {sources[0][0]}.")
    order = {g: i for i, g in enumerate(GROUPS)}
    rows.sort(key=lambda r: order[r["group"]])
    # resonators sharing the network (a bandpass: two tunings): each figure is for one resonator alone; the
    # coupled system's peaks lie either side of them
    tun = [r for r in rows if r["item"].endswith(("Helmholtz tuning", "coupled tuning"))]
    if len(tun) > 1:
        for r in tun:
            r["uncoupled"] = True
            r["note"] += " Tuning of this port alone. The coupled system's peaks lie either side."
    return rows
