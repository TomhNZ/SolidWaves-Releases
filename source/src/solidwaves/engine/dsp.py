"""The DSP signal chain: filter, crossover, EQ, gain, delay and polarity blocks as transfer functions H(f), a chain
graph from inputs through blocks to outputs, and the drive voltage of each driver.

Digital (the default, as a DSP processor runs it): each block is the bilinear transform of its analog prototype at
the sample rate, prewarped at its frequency, so it is what a miniDSP / DSP amplifier / Equalizer APO built from the
same settings does (the RBJ Audio EQ Cookbook filters are exactly these). Analog: the ideal prototype. Delay is
exact in both (e^-jwt, not rounded to samples).

Signal dict (the project's `signal`):
    mode "digital" | "analog", fs [Hz]
    inputs  [{id, name}]
    blocks  [{id, type, bypass, ...params}]        types: hp lp bp xo peq notch shelf allpass gain delay polarity mix
    wires   [[source, target]]                     source "id" or "id:port" (crossover ports low / mid / high)
    outputs [{id, name, drivers: [names]}]
A block's input is the sum of the wires into it, so any block mixes; an output's signal is the sum of its wires.
"""
from __future__ import annotations

import numpy as np
from scipy import signal as ss

FAMILIES = {"BW": "Butterworth", "LR": "Linkwitz-Riley", "BES": "Bessel", "VQ": "Variable Q"}
BLOCK_TYPES = {"hp": "High-pass", "lp": "Low-pass", "bp": "Band-pass", "xo": "Crossover", "peq": "Parametric EQ",
               "notch": "Notch", "shelf": "Shelf", "allpass": "All-pass", "gain": "Gain", "delay": "Delay",
               "polarity": "Polarity", "mix": "Mixer"}
BAND_TYPES = ("peak", "notch", "lowshelf", "highshelf", "allpass")


# ---- analog prototypes as zeros, poles, gain (s in rad/s) -------------------------------------------------
def _zpk_pass(kind: str, family: str, order: int, fc: float, Q: float | None = None):
    """High- / low-pass prototype at fc [Hz]: Butterworth, Linkwitz-Riley (two cascaded Butterworth of half the
    order, even orders), Bessel (phase-normalised, as crossover tools use it) or a 2nd-order Variable Q."""
    w = 2 * np.pi * fc
    btype = "highpass" if kind == "hp" else "lowpass"
    if family == "LR":
        if order % 2:
            raise ValueError("Linkwitz-Riley filters have even orders")
        z, p, k = ss.butter(order // 2, w, btype, analog=True, output="zpk")
        return np.concatenate([z, z]), np.concatenate([p, p]), k * k
    if family == "BES":
        return ss.bessel(order, w, btype, analog=True, output="zpk", norm="phase")
    if family == "VQ":
        q = float(Q or 0.707)
        p = np.roots([1 / w ** 2, 1 / (q * w), 1])
        if kind == "lp":
            return np.array([]), p, w ** 2
        return np.array([0.0, 0.0]), p, 1.0
    return ss.butter(order, w, btype, analog=True, output="zpk")


def _ba_band(t: str, f0: float, Q: float, gain_db: float):
    """RBJ prototypes (b, a in s / w0) for the EQ bands: their bilinear transforms are the cookbook biquads."""
    A = 10 ** (gain_db / 40)
    if t == "peak":
        return [1, A / Q, 1], [1, 1 / (A * Q), 1]
    if t == "notch":
        return [1, 0, 1], [1, 1 / Q, 1]
    if t == "lowshelf":
        sA = np.sqrt(A)
        return [A * 1, A * sA / Q, A * A], [A, sA / Q, 1]
    if t == "highshelf":
        sA = np.sqrt(A)
        return [A * A, A * sA / Q, A * 1], [1, sA / Q, A]
    if t == "allpass":
        return [1, -1 / Q, 1], [1, 1 / Q, 1]
    raise ValueError(f"unknown band type {t}")


def _eval_zpk(z, p, k, f, mode, fs, f_warp):
    """H at the frequencies f [Hz] of an analog prototype: as it is (analog), or its bilinear transform at fs,
    prewarped so that f_warp maps exactly (digital)."""
    f = np.asarray(f, float)
    if mode == "analog":
        s = 2j * np.pi * f
        num = np.prod([s - zi for zi in z], axis=0) if len(z) else np.ones_like(s)
        den = np.prod([s - pi for pi in p], axis=0) if len(p) else np.ones_like(s)
        return k * num / den
    wd = 2 * np.pi * f_warp
    wa = 2 * fs * np.tan(np.pi * min(f_warp, 0.499 * fs) / fs)  # prewarp: scale the prototype so wd lands at wa
    sc = wa / wd
    zd, pd, kd = ss.bilinear_zpk(np.asarray(z) * sc, np.asarray(p) * sc, k * sc ** (len(p) - len(z)), fs)
    _, h = ss.freqz_zpk(zd, pd, kd, worN=np.minimum(f, 0.4999 * fs), fs=fs)
    return h


def _ba_to_zpk(b, a, w0):
    """b, a in s / w0 -> zeros, poles, gain in s."""
    bb = np.array([c / w0 ** (len(b) - 1 - i) for i, c in enumerate(b)], float)
    aa = np.array([c / w0 ** (len(a) - 1 - i) for i, c in enumerate(a)], float)
    return ss.tf2zpk(bb, aa)


def band_response(band: dict, f, mode="digital", fs=48000.0):
    """One EQ band (peak, notch, low / high shelf, all-pass; 1st-order all-pass with order 1)."""
    if not band.get("on", True):
        return np.ones(len(np.atleast_1d(f)), complex)
    t, f0 = band.get("type", "peak"), float(band["f"])
    w0 = 2 * np.pi * f0
    if t == "allpass" and int(band.get("order", 2)) == 1:
        z, p, k = np.array([w0]), np.array([-w0]), -1.0
    else:
        z, p, k = _ba_to_zpk(*_ba_band(t, f0, float(band.get("Q", 0.707)), float(band.get("gain", 0.0))), w0)
    return _eval_zpk(z, p, k, f, mode, fs, f0)


def pass_response(kind, family, order, fc, f, mode="digital", fs=48000.0, Q=None):
    z, p, k = _zpk_pass(kind, family, int(order), float(fc), Q)
    return _eval_zpk(z, p, k, f, mode, fs, float(fc))


def _invert_high(family: str, order: int) -> bool:
    """The high band of a linked crossover is inverted where the two bands are 180 deg apart at fc and would
    cancel: LR2 and LR6 (order 2 mod 4), Butterworth 2nd order."""
    return (family == "LR" and order % 4 == 2) or (family == "BW" and order == 2)


def block_response(b: dict, f, mode="digital", fs=48000.0) -> dict:
    """{port: H(f)} of a block; one-output blocks use the port "". Bypass: H = 1 on every port."""
    f = np.atleast_1d(np.asarray(f, float))
    one = np.ones(len(f), complex)
    t = b["type"]
    if b.get("bypass"):
        ports = xo_ports(b) if t == "xo" else [""]
        return {pt: one for pt in ports}
    fam, order = b.get("family", "LR"), int(b.get("order", 4))
    if t in ("hp", "lp"):
        return {"": pass_response(t, fam, order, b["f"], f, mode, fs, b.get("Q"))}
    if t == "bp":
        return {"": pass_response("hp", fam, order, b["f_low"], f, mode, fs, b.get("Q"))
                * pass_response("lp", fam, order, b["f_high"], f, mode, fs, b.get("Q"))}
    if t == "xo":
        fx = list(b["f"]) if isinstance(b["f"], (list, tuple)) else [b["f"]]
        inv = -1.0 if _invert_high(fam, order) and b.get("auto_polarity", True) else 1.0
        lo = [pass_response("lp", fam, order, fc, f, mode, fs) for fc in fx]
        hi = [pass_response("hp", fam, order, fc, f, mode, fs) * inv for fc in fx]
        if len(fx) == 1:
            return {"low": lo[0], "high": hi[0]}
        return {"low": lo[0], "mid": hi[0] * lo[1], "high": hi[1]}
    if t in ("peq", "notch", "shelf"):
        bands = b.get("bands") or [b]
        h = one.copy()
        for bd in bands:
            h = h * band_response(bd, f, mode, fs)
        return {"": h}
    if t == "allpass":
        return {"": band_response(dict(type="allpass", f=b["f"], Q=b.get("Q", 0.707), order=b.get("order", 2)),
                                  f, mode, fs)}
    if t == "gain":
        return {"": one * 10 ** (float(b.get("db", 0.0)) / 20)}
    if t == "delay":
        return {"": np.exp(-2j * np.pi * f * float(b.get("ms", 0.0)) * 1e-3)}
    if t == "polarity":
        return {"": -one if b.get("invert") else one}
    if t == "mix":
        return {"": one}
    raise ValueError(f"unknown block type {t}")


def xo_ports(b: dict) -> list:
    n = len(b["f"]) + 1 if isinstance(b.get("f"), (list, tuple)) else 2
    return ["low", "high"] if n == 2 else ["low", "mid", "high"]


# ---- the chain ----------------------------------------------------------------------------------------
def _split(ref: str):
    nid, _, port = ref.partition(":")
    return nid, port


def chain_responses(sig: dict, f, mode: str | None = None, fs: float | None = None) -> dict:
    """{output id: H(f)} of every output: the sum over the paths from the inputs (each input at 0 dB)."""
    f = np.atleast_1d(np.asarray(f, float))
    mode = mode or sig.get("mode", "digital")
    fs = float(fs or sig.get("fs", 48000.0))
    inputs = {i["id"] for i in sig.get("inputs", [])}
    blocks = {b["id"]: b for b in sig.get("blocks", [])}
    into = {}
    for src, dst in sig.get("wires", []):
        into.setdefault(dst, []).append(src)
    memo_in, memo_blk, busy = {}, {}, set()

    def node_in(nid):
        if nid in memo_in:
            return memo_in[nid]
        if nid in busy:
            raise ValueError(f"the signal chain loops at {nid}")
        busy.add(nid)
        h = np.ones(len(f), complex) if nid in inputs else np.zeros(len(f), complex)
        for src in into.get(nid, []):
            h = h + port_out(src)
        busy.discard(nid)
        memo_in[nid] = h
        return h

    def port_out(ref):
        nid, port = _split(ref)
        if nid in inputs:
            return node_in(nid)
        if nid not in blocks:
            raise ValueError(f"wire from an unknown block {nid}")
        if nid not in memo_blk:
            memo_blk[nid] = block_response(blocks[nid], f, mode, fs)
        r = memo_blk[nid]
        if port not in r:
            port = next(iter(r)) if len(r) == 1 else port
        if port not in r:
            raise ValueError(f"{nid} has no output {port!r}")
        return node_in(nid) * r[port]

    out = {}
    for o in sig.get("outputs", []):
        h = np.zeros(len(f), complex)
        for src in into.get(o["id"], []):
            h = h + port_out(src)
        out[o["id"]] = -h if o.get("invert") else h     # the output's Invert (the amplifier channel's polarity)
    return out


def driver_voltages(sig: dict, f, level: float = 2.83, mode: str | None = None, fs: float | None = None) -> dict:
    """{driver: V(f)} for the drivers wired to an output: the input level times the output's chain. Drivers on no
    output are not in the dict (they keep their own drive)."""
    H = chain_responses(sig, f, mode, fs)
    out = {}
    for o in sig.get("outputs", []):
        for d in o.get("drivers", []):
            out[d] = out.get(d, 0) + level * H[o["id"]]
    return out


def output_of(sig: dict, driver: str) -> str | None:
    return next((o["id"] for o in sig.get("outputs", []) if driver in o.get("drivers", [])), None)


LAYOUT_KEYS = ("pos", "moved")                   # where a block is drawn on the canvas: no part of the sound


def sound_of(sig: dict | None) -> dict | None:
    """The chain without its canvas layout: what the drive voltages depend on."""
    if not sig:
        return None
    out = {k: v for k, v in sig.items() if k != "view"}
    for k in ("inputs", "blocks", "outputs"):
        if k in out:
            out[k] = [{a: b for a, b in x.items() if a not in LAYOUT_KEYS} for x in out[k]]
    return out


def same_chain(a: dict | None, b: dict | None) -> bool:
    """Two chains give the same drive voltages: equal apart from the canvas layout (B-219: a block moved on the
    canvas changes no curve). No chain and an empty one differ: a run without a chain has no outputs."""
    import json
    return json.dumps(sound_of(a), sort_keys=True, default=float) == json.dumps(sound_of(b), sort_keys=True,
                                                                               default=float)


# ---- presets -------------------------------------------------------------------------------------------
def direct(drivers: list, mode="digital", fs=48000.0) -> dict:
    """One input, one output per driver, no blocks: every driver at the input level (the results unchanged)."""
    outs = [dict(id=f"out{i + 1}", name=f"Out {i + 1}", drivers=[d]) for i, d in enumerate(drivers)]
    return dict(mode=mode, fs=fs, inputs=[dict(id="in1", name="Input 1")], blocks=[],
                wires=[["in1", o["id"]] for o in outs], outputs=outs)


def two_way(low: list, high: list, fc: float, family="LR", order=4, mode="digital", fs=48000.0) -> dict:
    """Input -> a linked 2-way crossover -> Out 1 (the low drivers), Out 2 (the high drivers). Where the bands would
    cancel (LR2, LR6, BW2) the high output is inverted (the output's Invert, as the user sets it on a DSP)."""
    inv = _invert_high(family, int(order))
    return dict(mode=mode, fs=fs, inputs=[dict(id="in1", name="Input 1")],
                blocks=[dict(id="xo1", type="xo", family=family, order=order, f=[fc], auto_polarity=False)],
                wires=[["in1", "xo1"], ["xo1:low", "out1"], ["xo1:high", "out2"]],
                outputs=[dict(id="out1", name="Out 1", drivers=list(low)),
                         dict(id="out2", name="Out 2", drivers=list(high), invert=inv)])


def three_way(low: list, mid: list, high: list, f1: float, f2: float, family="LR", order=4, mode="digital",
              fs=48000.0) -> dict:
    inv = _invert_high(family, int(order))               # as the linked crossover did it: mid and high inverted
    return dict(mode=mode, fs=fs, inputs=[dict(id="in1", name="Input 1")],
                blocks=[dict(id="xo1", type="xo", family=family, order=order, f=[f1, f2], auto_polarity=False)],
                wires=[["in1", "xo1"], ["xo1:low", "out1"], ["xo1:mid", "out2"], ["xo1:high", "out3"]],
                outputs=[dict(id="out1", name="Out 1", drivers=list(low)),
                         dict(id="out2", name="Out 2", drivers=list(mid), invert=inv),
                         dict(id="out3", name="Out 3", drivers=list(high), invert=inv)])


def describe(b: dict) -> str:
    """A block in a few words: 'LR4 300 Hz', 'BW2 HP 25 Hz', '-3.0 dB', '0.31 ms'."""
    t = b["type"]
    if b.get("bypass"):
        return "bypassed"
    fam = {"BW": "BW", "LR": "LR", "BES": "Bes", "VQ": "Q"}.get(b.get("family", "LR"), "")
    if t in ("hp", "lp"):
        return f"{fam}{b.get('order', 4)} {t.upper()} {b['f']:g} Hz"
    if t == "bp":
        return f"{fam}{b.get('order', 4)} {b['f_low']:g}-{b['f_high']:g} Hz"
    if t == "xo":
        fx = b["f"] if isinstance(b["f"], (list, tuple)) else [b["f"]]
        return f"{fam}{b.get('order', 4)} " + " / ".join(f"{x:g}" for x in fx) + " Hz"
    if t in ("peq", "notch", "shelf"):
        bands = b.get("bands") or [b]
        return f"{sum(1 for x in bands if x.get('on', True))} of {len(bands)} bands" if len(bands) > 1 else \
            f"{bands[0].get('type', 'peak')} {bands[0]['f']:g} Hz"
    if t == "gain":
        return f"{b.get('db', 0.0):+.1f} dB"
    if t == "delay":
        return f"{b.get('ms', 0.0):.2f} ms"
    if t == "polarity":
        return "inverted" if b.get("invert") else "normal"
    if t == "allpass":
        return f"all-pass {b['f']:g} Hz"
    return BLOCK_TYPES.get(t, t)


# ---- export: biquads as a DSP runs them ---------------------------------------------------------------
def _digital_sos(z, p, k, fs, f_warp) -> np.ndarray:
    """Second-order sections of the bilinear transform of an analog prototype, prewarped at f_warp (the filters
    _eval_zpk evaluates)."""
    wd = 2 * np.pi * f_warp
    wa = 2 * fs * np.tan(np.pi * min(f_warp, 0.499 * fs) / fs)
    sc = wa / wd
    zd, pd, kd = ss.bilinear_zpk(np.asarray(z) * sc, np.asarray(p) * sc, k * sc ** (len(p) - len(z)), fs)
    return ss.zpk2sos(zd, pd, kd)


def block_sections(b: dict, port: str = "", fs: float = 48000.0) -> dict:
    """What a block does on one of its outputs, as a DSP is set: dict(sos [n x 6] biquads at fs, gain (linear),
    delay_ms, invert). Bypass: nothing."""
    out = dict(sos=np.zeros((0, 6)), gain=1.0, delay_ms=0.0, invert=False)
    if b.get("bypass"):
        return out
    t, fam, order = b["type"], b.get("family", "LR"), int(b.get("order", 4))
    secs = []

    def add(kind, fc):
        z, p, k = _zpk_pass(kind, fam, order, float(fc), b.get("Q"))
        secs.append(_digital_sos(z, p, k, fs, float(fc)))
    if t in ("hp", "lp"):
        add(t, b["f"])
    elif t == "bp":
        add("hp", b["f_low"])
        add("lp", b["f_high"])
    elif t == "xo":
        fx = list(b["f"]) if isinstance(b["f"], (list, tuple)) else [b["f"]]
        port = port or "low"
        if port == "low":
            add("lp", fx[0])
        elif port == "high":
            add("hp", fx[-1])
            out["invert"] = bool(_invert_high(fam, order) and b.get("auto_polarity", True))
        else:                                            # mid of a 3-way
            add("hp", fx[0])
            add("lp", fx[1])
    elif t in ("peq", "notch", "shelf", "allpass"):
        bands = (b.get("bands") or [b]) if t != "allpass" else [dict(type="allpass", f=b["f"], Q=b.get("Q", 0.707),
                                                                    order=b.get("order", 2))]
        for bd in bands:
            if not bd.get("on", True):
                continue
            f0 = float(bd["f"])
            w0 = 2 * np.pi * f0
            if bd.get("type") == "allpass" and int(bd.get("order", 2)) == 1:
                z, p, k = np.array([w0]), np.array([-w0]), -1.0
            else:
                z, p, k = _ba_to_zpk(*_ba_band(bd.get("type", "peak"), f0, float(bd.get("Q", 0.707)),
                                               float(bd.get("gain", 0.0))), w0)
            secs.append(_digital_sos(z, p, k, fs, f0))
    elif t == "gain":
        out["gain"] = 10 ** (float(b.get("db", 0.0)) / 20)
    elif t == "delay":
        out["delay_ms"] = float(b.get("ms", 0.0))
    elif t == "polarity":
        out["invert"] = bool(b.get("invert"))
    if secs:
        out["sos"] = np.vstack(secs)
    return out


def output_sections(sig: dict, fs: float | None = None) -> dict:
    """{output id: dict(sos, gain, delay_ms, invert, path [block ids]) or dict(error)} for every output: its chain
    from the input as one series of biquads (a DSP output channel). An output fed by several paths (a mixer, two
    wires) cannot be one channel: error."""
    fs = float(fs or sig.get("fs", 48000.0))
    inputs = {i["id"] for i in sig.get("inputs", [])}
    blocks = {b["id"]: b for b in sig.get("blocks", [])}
    into = {}
    for src, dst in sig.get("wires", []):
        into.setdefault(dst, []).append(src)
    out = {}
    for o in sig.get("outputs", []):
        node, path, ok = o["id"], [], True
        acc = dict(sos=[], gain=1.0, delay_ms=0.0, invert=False)
        while node not in inputs:
            srcs = into.get(node, [])
            if len(srcs) != 1:
                ok = False
                break
            nid, port = _split(srcs[0])
            if nid in inputs:
                break
            b = blocks.get(nid)
            if b is None:
                ok = False
                break
            s = block_sections(b, port, fs)
            acc["sos"].insert(0, s["sos"])
            acc["gain"] *= s["gain"]
            acc["delay_ms"] += s["delay_ms"]
            acc["invert"] ^= s["invert"]
            path.insert(0, nid)
            node = nid
        if not ok:
            out[o["id"]] = dict(error="fed by more than one path, such as a mixer or two wires. Not one channel.")
            continue
        acc["sos"] = np.vstack(acc["sos"]) if acc["sos"] else np.zeros((0, 6))
        acc["invert"] ^= bool(o.get("invert"))
        acc["path"] = path
        out[o["id"]] = acc
    return out


def export_text(sig: dict, fmt: str = "biquads") -> str:
    """The chain as text a DSP takes: "biquads" (miniDSP style: b0, b1, b2, a1, a2 with a1, a2 negated, per
    output) or "apo" (Equalizer APO config: one Channel section per output)."""
    fs = float(sig.get("fs", 48000.0))
    secs = output_sections(sig, fs)
    names = {o["id"]: o.get("name", o["id"]) for o in sig.get("outputs", [])}
    drv = {o["id"]: ", ".join(o.get("drivers", [])) for o in sig.get("outputs", [])}
    lines = []
    if fmt == "apo":
        lines.append(f"# SolidWaves signal chain, {fs / 1000:g} kHz: one Channel section per output (set the channel "
                     "numbers to your outputs)")
    else:
        lines.append(f"# SolidWaves signal chain, biquads at {fs / 1000:g} kHz (a1, a2 negated as miniDSP takes them)")
    for k, (oid, s) in enumerate(secs.items(), start=1):
        lines.append("")
        lines.append(f"# {names[oid]}" + (f": {drv[oid]}" if drv[oid] else ""))
        if "error" in s:
            lines.append(f"# {s['error']}")
            continue
        g_db = 20 * np.log10(max(s["gain"], 1e-12))
        if fmt == "apo":
            lines.append(f"Channel: {k}")
            if abs(g_db) > 1e-9:
                lines.append(f"Preamp: {g_db:.2f} dB")
            for i, row in enumerate(s["sos"], start=1):
                b0, b1, b2, a0, a1, a2 = row
                lines.append(f"Filter {i}: ON IIR Order 2 Coefficients {b0:.12g} {b1:.12g} {b2:.12g} {a0:.12g} {a1:.12g} "
                             f"{a2:.12g}")
            if s["delay_ms"]:
                lines.append(f"Delay: {s['delay_ms']:.4f} ms")
            if s["invert"]:
                lines.append("# polarity inverted: invert this output on the processor")
        else:
            for i, row in enumerate(s["sos"], start=1):
                b0, b1, b2, a0, a1, a2 = row / row[3]
                lines += [f"biquad{i},", f"b0={b0:.15g},", f"b1={b1:.15g},", f"b2={b2:.15g},", f"a1={-a1:.15g},",
                          f"a2={-a2:.15g}" + ("," if i < len(s["sos"]) else "")]
            lines.append(f"# gain {g_db:+.2f} dB, delay {s['delay_ms']:.4f} ms, polarity "
                         f"{'inverted' if s['invert'] else 'normal'}")
    return "\n".join(lines) + "\n"
