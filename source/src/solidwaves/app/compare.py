"""Kept results: what changed between two runs, in a few words, for the label of the earlier one."""
from __future__ import annotations


def _losses_text(lo: dict | None) -> str:
    st = (lo or {}).get("stuffing") or {}
    parts = []
    if st.get("density"):
        parts.append(f"stuffed {st['density']:g} g/L")
    if (lo or {}).get("QB"):
        parts.append(f"QB {lo['QB']:g}")
    return ", ".join(parts) or "no stuffing"


def measured_data(entry: dict | None) -> tuple[dict, dict]:
    """(FRD, ZMA) of a driver entry that "Use FRD / ZMA data" switches: the ZMA only when the entry has no voice-coil
    loss of its own (an entry with L2, R2 carries its ZMA in its T/S whatever the tick). Empty dicts: no such data."""
    e = entry if isinstance(entry, dict) else {}
    return e.get("frd") or {}, (e.get("zma") or {}) if not e.get("L2") else {}


def _entry(e) -> dict | None:
    """A driver element's library entry; None when it holds none (or not a dict)."""
    v = e.params.get("driver")
    return v if isinstance(v, dict) else None


def change_label(prev, cur, region_names: dict | None = None, limit: int = 46) -> str:
    """The earlier definition `prev` as it differs from `cur`: "half space", "Air 2 no stuffing", "Air 1 as line",
    "without Brace 3", "SS10-22"; "earlier run" when nothing in the definition differs."""
    names = region_names or {}
    out = []
    if prev.environment() != cur.environment() or \
            [(e.params.get("axis"), round(e.params.get("value", 0), 4)) for e in prev.planes()] != \
            [(e.params.get("axis"), round(e.params.get("value", 0), 4)) for e in cur.planes()]:
        out.append(prev.environment())
    pm = {tuple(sorted(r["caps"])): r for r in prev.region_models}
    cm = {tuple(sorted(r["caps"])): r for r in cur.region_models}
    for caps in sorted(set(pm) | set(cm)):
        a, b = pm.get(caps, {}), cm.get(caps, {})
        nm = names.get(caps, "+".join(caps))
        if (a.get("losses") or None) != (b.get("losses") or None):
            out.append(f"{nm} {_losses_text(a.get('losses'))}")
        if a.get("model") != b.get("model"):
            out.append(f"{nm} as {a.get('model') or 'automatic'}")
    pe = {e.name: e for e in prev.elements}
    ce = {e.name: e for e in cur.elements}
    for n in pe:
        if n not in ce and pe[n].kind not in ("floor", "wall"):
            out.append(f"with {n}")
    for n in ce:
        if n not in pe and ce[n].kind not in ("floor", "wall"):
            out.append(f"without {n}")
    from ..engine.measured import use_frd_default
    for n in set(pe) & set(ce):
        a, b = pe[n], ce[n]
        drv = a.kind == b.kind == "driver"           # only a driver's "driver" is a library entry (a driver-split
        entry = _entry(a) if drv else None           # interface keeps the driver's name there: VM 12.11 S1)
        dflt = use_frd_default(entry)
        fr, zm = measured_data(entry)
        if drv and (fr or zm) and a.params.get("use_frd", dflt) != b.params.get("use_frd", dflt):
            data = "FRD & ZMA" if fr and zm else "FRD" if fr else "ZMA"
            out.append(f"{n} measured {data}" if a.params.get("use_frd", dflt) else f"{n} simulated")
        elif drv and a.params.get("driver") != b.params.get("driver"):
            out.append((entry or {}).get("name") or f"{n} other T/S")
        elif a.kind == b.kind == "brace" and a.params.get("mode") != b.params.get("mode"):
            out.append(f"{n} {a.params.get('mode')}")
        elif a.params != b.params and a.kind not in ("floor", "wall", "ear") and (a.kind != "driver"):
            out.append(f"{n} before edit")
    if (prev.signal or None) != (cur.signal or None):    # the DSP chain: its crossover, or no DSP
        out.append(_signal_text(prev, cur))
    text = ", ".join(out) or "earlier run"
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _wiring_text(sg: dict, cg: dict) -> str:
    """The earlier chain's wiring where only the outputs' wiring differs: 'Out 1 parallel 9', 'Out 1 3 x 3',
    'Out 1 Driver 2 reversed'; '' otherwise."""
    from ..engine.wiring import describe
    po = {o["id"]: o for o in sg.get("outputs", [])}
    co = {o["id"]: o for o in cg.get("outputs", [])}
    keys = ("wiring", "series", "reverse", "drivers", "pos", "moved")
    if set(po) != set(co) or sg.get("wires") != cg.get("wires"):
        return ""
    out = []
    for k, a in po.items():
        b = co[k]
        if {x: v for x, v in a.items() if x not in keys} != {x: v for x, v in b.items() if x not in keys} \
                or sorted(a.get("drivers", [])) != sorted(b.get("drivers", [])):
            return ""
        if describe(a) != describe(b):
            n = len(a.get("drivers", []))
            how = describe(a)
            out.append(f"{a.get('name', k)} {how}" + (f" {n}" if how in ("parallel", "series") else ""))
        elif a.get("drivers") != b.get("drivers"):
            out.append(f"{a.get('name', k)} earlier string order")
        elif sorted(a.get("reverse", [])) != sorted(b.get("reverse", [])):
            rev = [d for d in a.get("reverse", []) if d in a.get("drivers", [])]
            out.append(f"{a.get('name', k)} " + (f"{', '.join(rev)} reversed" if rev else "no driver reversed"))
    return ", ".join(out)


def _signal_text(d, cur=None) -> str:
    """'no DSP', 'DSP bypassed', 'no filters', 'XO LR4 300 Hz', and against the chain after it (`cur`): 'without
    Parametric EQ', 'with High-pass', 'before High-pass edit', 'before DSP settings'; else 'DSP chain before edit'."""
    sg = d.signal or {}
    if not d.dsp_active():
        return "DSP bypassed" if sg.get("bypass") else "no DSP"
    live = [b for b in sg.get("blocks", []) if not b.get("bypass")]
    cg = (cur.signal or {}) if cur is not None else None
    wired = _wiring_text(sg, cg) if cg is not None and cur.dsp_active() else ""
    if not live:                                     # a direct chain: its outputs regrouped or rewired
        if not wired and cg is not None and cur.dsp_active() and sg.get("blocks", []) == cg.get("blocks", []) \
                and (sg.get("wires") != cg.get("wires") or sg.get("outputs") != cg.get("outputs")):
            wired = "before rewiring"
        return wired or "no filters"
    if cg is not None and d.dsp_active() and cur.dsp_active():
        from ..engine.dsp import BLOCK_TYPES
        nm = lambda b: b.get("name") or BLOCK_TYPES.get(b.get("type"), "block")   # noqa: E731
        pb = {b["id"]: b for b in sg.get("blocks", [])}
        cb = {b["id"]: b for b in cg.get("blocks", [])}
        added = [nm(cb[k]) for k in cb if k not in pb]
        gone = [nm(pb[k]) for k in pb if k not in cb]
        edited = [nm(pb[k]) for k in pb if k in cb and pb[k] != cb[k]]
        parts = ([f"without {', '.join(added)}"] if added else []) + ([f"with {', '.join(gone)}"] if gone else []) \
            + ([f"before {', '.join(edited)} edit"] if edited else [])
        if parts:
            return ", ".join(parts)
        if (sg.get("mode"), sg.get("fs")) != (cg.get("mode"), cg.get("fs")):
            return "before DSP settings"
        if wired:
            return wired
        if sg.get("wires") != cg.get("wires") or sg.get("outputs") != cg.get("outputs"):
            return "before rewiring"
    xo = [b for b in live if b.get("type") == "xo"]
    if xo and len(sg.get("blocks", [])) == 1:
        from ..engine.dsp import describe
        return "XO " + describe(xo[0])
    return "DSP chain before edit"
