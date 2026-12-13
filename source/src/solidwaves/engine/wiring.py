"""Series / parallel wiring of the drivers on the amplifier outputs, solved as a circuit on the terminal admittance
matrix (no new acoustic solve).

An output (an amplifier channel) drives its `drivers` list:
    wiring "parallel" (the default): every driver at the channel voltage;
    wiring "series": all in one string;
    wiring "sp" with `series` = drivers per string: consecutive chunks of the list in series, the strings in
    parallel;
    `reverse` [names]: those drivers connected with reversed polarity.
In a string the current is common and the voltage divides by each driver's own load, which depends on the air it
shares with the others, so the split is solved, not V / n. Per frequency the unknowns are every driver's terminal
voltage V_k and one current I_s per string:
    sum_j Y_kj V_j = s_k I_s       for each driver k in string s (s_k = -1 when reversed);
    sum_{k in s} s_k V_k = V_ch    for each string;
    V_k = s_k V_ch                 for each driver on a parallel output (summed over outputs, as before);
    V_k = E_k                      for a driver on no output.
Y_jk is the current in driver j per volt on driver k (Tier 1: Tier1Units.Y; Tier 2 drivers give the same matrix;
Tier 0: a diagonal of the drivers' own 1 / Zin). The channel's load is V_ch / I_ch with I_ch the sum of its string
currents and parallel drivers' currents."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

WIRINGS = (("parallel", "Parallel"), ("series", "Series"), ("sp", "Series-parallel"))
LOW_LOAD = 2.0                                       # an amplifier load below this [ohm] is flagged


def strings(out: dict) -> list[list[str]]:
    """The output's strings of drivers in series (a parallel output: one string per driver)."""
    ds = list(out.get("drivers", []))
    w = out.get("wiring", "parallel")
    if not ds:
        return []
    if w == "series":
        return [ds]
    if w == "sp":
        n = max(1, int(out.get("series", 1) or 1))
        return [ds[i:i + n] for i in range(0, len(ds), n)]
    return [[d] for d in ds]


def divisors(n: int) -> list[int]:
    """Drivers per string that give equal strings."""
    return [k for k in range(1, n + 1) if n % k == 0]


def snap(n: int, k: int) -> int:
    """The divisor of n nearest to k drivers per string (a tie: the larger, the higher load)."""
    return min(divisors(max(int(n), 1)), key=lambda d: (abs(d - int(k or 1)), -d))


def fit(out: dict) -> bool:
    """After its drivers changed: a series-parallel output's drivers per string snapped to a divisor of the count
    (equal strings), `reverse` kept to its drivers. True when the string size changed."""
    ds = out.get("drivers", [])
    if out.get("reverse"):
        rev = [d for d in out["reverse"] if d in ds]
        if rev:
            out["reverse"] = rev
        else:
            out.pop("reverse")
    if out.get("wiring") == "sp" and ds:
        k = int(out.get("series", 1) or 1)
        new = snap(len(ds), k)
        if new != k:
            out["series"] = new
            return True
    return False


def equal(out: dict) -> bool:
    """All strings the same length."""
    return len({len(s) for s in strings(out)}) <= 1


def layout(out: dict) -> tuple[int, int]:
    """(strings, drivers per string): parallel 9 -> (9, 1), series 9 -> (1, 9), 3 x 3 -> (3, 3)."""
    st = strings(out)
    return (len(st), max((len(s) for s in st), default=0))


def describe(out: dict) -> str:
    """'parallel', 'series', '3 x 3' (strings x drivers per string); unequal strings by their lengths, '3+3+2'."""
    n = len(out.get("drivers", []))
    m, k = layout(out)
    if n <= 1 or k == 1:
        return "parallel"
    if m == 1:
        return "series"
    if not equal(out):
        return "+".join(str(len(s)) for s in strings(out))
    return f"{m} x {k}"


def nominal(out: dict, Re: dict) -> float | None:
    """The output's DC resistance from its drivers' Re (strings summed, strings in parallel)."""
    st = strings(out)
    if not st or any(d not in Re or not Re[d] for s in st for d in s):
        return None
    g = sum(1.0 / sum(float(Re[d]) for d in s) for s in st)
    return 1.0 / g if g > 0 else None


def active(sig: dict | None) -> bool:
    """A signal with a wired group: a series string or a reversed driver (parallel without reversal is the plain
    chain voltage)."""
    for o in (sig or {}).get("outputs", []):
        if o.get("reverse") and set(o["reverse"]) & set(o.get("drivers", [])):
            return True
        if any(len(s) > 1 for s in strings(o)):
            return True
    return False


@dataclass
class WiringSolution:
    V: dict                                   # driver -> terminal voltage (f)
    I_out: dict                               # output id -> channel current (f)
    Z_out: dict                               # output id -> channel load V_ch / I_ch (f)
    I_string: dict = field(default_factory=dict)   # output id -> [string currents (f)]
    residual: float = 0.0                     # largest Kirchhoff residual (relative)


def solve(Y: np.ndarray, drivers: list, outputs: list, Vch: dict, fixed: dict | None = None) -> WiringSolution:
    """The circuit at every frequency. Y: (nf, n, n) admittance matrix in `drivers` order; outputs: the signal's
    output dicts; Vch {output id: channel voltage (f) or number}; fixed {driver: voltage} for the drivers on no
    output (default 0). A driver in a string belongs to the first output that strings it; on parallel outputs its
    voltages add (a driver on two outputs, as the chain did before)."""
    Y = np.asarray(Y, complex)
    nf, n = Y.shape[0], len(drivers)
    idx = {d: k for k, d in enumerate(drivers)}
    fixed = fixed or {}
    # the strings (2 or more drivers) carry an unknown current; every other driver has a known voltage
    st_list, owner, sign = [], {}, {}
    for o in outputs:
        rev = set(o.get("reverse", []))
        for s in strings(o):
            s = [d for d in s if d in idx]
            for d in s:
                sign.setdefault((o["id"], d), -1.0 if d in rev else 1.0)
            if len(s) > 1 and not any(d in owner for d in s):
                for d in s:
                    owner[d] = len(st_list)
                st_list.append((o["id"], s))
    m = len(st_list)
    N = n + m
    vch = {o["id"]: np.broadcast_to(np.asarray(Vch.get(o["id"], 0.0), complex), (nf,)) for o in outputs}
    outs = [o["id"] for o in outputs]
    # right-hand sides: column 0 the actual drive, column 1 + q output q alone at 1 V (its own load)
    K = 1 + len(outs)
    A = np.zeros((nf, N, N), complex)
    B = np.zeros((nf, N, K), complex)
    known = {}                                        # driver -> [(output id or None, sign)]
    for o in outputs:
        for s in strings(o):
            if len(s) == 1 and s[0] in idx and s[0] not in owner:
                known.setdefault(s[0], []).append((o["id"], sign[(o["id"], s[0])]))
    for d, k in idx.items():
        if d in owner:
            si = owner[d]
            A[:, k, :n] = Y[:, k, :]
            A[:, k, n + si] = -sign[(st_list[si][0], d)]
        else:
            A[:, k, k] = 1.0
            if d in known:
                for oid, sg in known[d]:
                    B[:, k, 0] += sg * vch[oid]
                    B[:, k, 1 + outs.index(oid)] += sg
            else:
                B[:, k, 0] = fixed.get(d, 0.0)
    for si, (oid, s) in enumerate(st_list):
        for d in s:
            A[:, n + si, idx[d]] = sign[(oid, d)]
        B[:, n + si, 0] = vch[oid]
        B[:, n + si, 1 + outs.index(oid)] = 1.0
    X = np.linalg.solve(A, B)                         # (nf, N, K)
    V = {d: X[:, idx[d], 0] for d in drivers}
    I_term = np.einsum("fij,fjk->fik", Y, X[:, :n, :])   # every driver's current, each right-hand side
    res = np.abs(np.einsum("fij,fjk->fik", A, X) - B)
    scale = max(float(np.max(np.abs(B))), 1e-30)
    I_out, Z_out, I_str = {}, {}, {}
    for q, o in enumerate(outputs):
        oid = o["id"]
        cur = np.zeros((nf, K), complex)
        mine = []
        for si, (sid, s) in enumerate(st_list):
            if sid == oid:
                cur += X[:, n + si, :]
                mine.append(X[:, n + si, 0])
        for d, lst in known.items():
            for x, sg in lst:
                if x == oid:
                    cur += sg * I_term[:, idx[d], :]
        I_out[oid] = cur[:, 0]
        I_str[oid] = mine
        v = vch[oid]
        ref = max(float(np.max(np.abs(v))), 1e-30)
        with np.errstate(divide="ignore", invalid="ignore"):
            alone = 1.0 / cur[:, 1 + q]
            Z_out[oid] = np.where(np.abs(v) > 1e-6 * ref, v / cur[:, 0], alone) if np.any(v != 0) else alone
    return WiringSolution(V, I_out, Z_out, I_str, float(np.max(res)) / scale if res.size else 0.0)


def admittance(units) -> np.ndarray:
    """(nf, n, n) terminal admittance matrix of Tier1Units (current in j per volt on k)."""
    return np.moveaxis(np.array([[units.Y(j, k) for k in units.drivers] for j in units.drivers]), 2, 0)


def channel_voltages(sig: dict, f, level: float = 2.83) -> dict:
    """{output id: V_ch(f)}: the input level through the output's chain; a bypassed chain: the level on every
    output."""
    from . import dsp
    f = np.atleast_1d(np.asarray(f, float))
    if sig.get("bypass"):
        return {o["id"]: np.full(len(f), level, complex) for o in sig.get("outputs", [])}
    H = dsp.chain_responses(sig, f)
    return {k: level * v for k, v in H.items()}


def terminal_voltages(units, sig: dict, level: float = 2.83, Y: np.ndarray | None = None) -> WiringSolution:
    """The drivers' terminal voltages of a Tier1Units set for the signal's chain and wiring (drivers on no output
    at their own E)."""
    Y = admittance(units) if Y is None else Y
    return solve(Y, list(units.drivers), sig.get("outputs", []), channel_voltages(sig, units.f, level),
                 {d: units.E.get(d, level) for d in units.drivers})


def group_impedance(Zd: dict, out: dict) -> np.ndarray | None:
    """Tier 0: the output's load from its drivers' own impedances (no coupling): strings summed, in parallel."""
    st = [[d for d in s if d in Zd] for s in strings(out)]
    st = [s for s in st if s]
    if not st:
        return None
    return 1.0 / sum(1.0 / sum(np.asarray(Zd[d], complex) for d in s) for s in st)


def uncoupled_fractions(Zd: dict, out: dict) -> dict:
    """Tier 0: each driver's share of the channel voltage (V_k / V_ch) when the drivers do not share air."""
    rev = set(out.get("reverse", []))
    fr = {}
    for s in strings(out):
        s = [d for d in s if d in Zd]
        tot = sum(np.asarray(Zd[d], complex) for d in s)
        for d in s:
            fr[d] = (-1.0 if d in rev else 1.0) * np.asarray(Zd[d], complex) / tot
    return fr


def grouped(out: dict) -> bool:
    """An output with two or more drivers: a group with its own amplifier load."""
    return len(out.get("drivers", [])) > 1


def amp_name(out: dict) -> str:
    return f"{out.get('name', out['id'])} (amplifier)"


def tier0_wired(curves: dict, sig: dict | None, E: dict | None = None, level: float = 2.83) -> tuple[dict, dict]:
    """Tier 0 textbook curves through the wiring: each driver's curve (computed at its own E [V]) scaled to its
    share of the channel voltage at `level` (uncoupled drivers: a string divides by their own Zin), and each group's
    load. Returns (curves, {"Out 1 (amplifier)": dict(Zin, label)})."""
    out_c, amps = dict(curves), {}
    E = E or {}
    for o in (sig or {}).get("outputs", []):
        ds = [d for d in o.get("drivers", []) if d in curves and curves[d].get("Zin") is not None]
        if len(ds) < 2:
            continue
        Zd = {d: curves[d]["Zin"] for d in ds}
        sub = dict(o, drivers=ds)
        if any(len(s) > 1 for s in strings(sub)) or set(o.get("reverse", [])) & set(ds):
            for d, fr in uncoupled_fractions(Zd, sub).items():
                k = fr * level / float(abs(E.get(d, 2.83) or 2.83))
                c = dict(curves[d])
                for key in ("u", "x", "p", "U_port"):
                    if c.get(key) is not None:
                        c[key] = np.asarray(c[key]) * k
                c["label"] = f"{c.get('label', 'Tier 0')}, {describe(sub)}"
                out_c[d] = c
        amps[amp_name(o)] = dict(Zin=group_impedance(Zd, sub),
                                 label=f"Tier 0: {len(ds)} drivers, {describe(sub)}")
    return out_c, amps
